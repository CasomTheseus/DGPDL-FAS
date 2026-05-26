"""
DGPDL: Domain-Guided Prompt Distribution Learning for Generalizable Face Anti-spoofing (ICCV-25)
"""
import os.path as osp
import torch, copy
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from contextlib import nullcontext
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.data.datasets import build_dataset
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from util.utils_FAS import cross_entropy
from util.loss import orthogonal_loss, dissimilar_loss, MMD_loss
_tokenizer = _Tokenizer()
from trainers.trainer_fas import TrainerX
from util.loss import consistency_loss


def get_default_device(cfg):
    if torch.cuda.is_available():
        return torch.device('cuda:%d' % cfg.TRAINER.GPU[0])
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(device, enabled):
    if enabled and device.type == "cuda":
        return autocast()
    return nullcontext()


class Attention_base2map(nn.Module):
    def __init__(self, dim, qkv_bias=False):
        super().__init__()
        head_dim = dim
        self.scale = head_dim ** -0.5  # 0.125
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)

    def forward(self, query, bases):
        [B, C], N = query.shape, bases.shape[0]
        query = query.unsqueeze(1)  # (B, 1, C)
        bases = bases.unsqueeze(0).expand(B, -1, -1)  # (B, N, C)
        q = self.wq(query)
        k = self.wk(bases)
        v = self.wv(bases)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, 1, N)
        attn = attn.softmax(dim=-1)
        map = attn @ v
        return map, attn

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    design_details = {"trainer": 'DGPDL',
                      "vision_depth": 0, "language_depth": 0,
                      "vision_ctx": 0, "language_ctx": 0,
                      "dgpdl_da_length": cfg.TRAINER.DGPDL.N_DACTX,
                      "dgpdl_ds_length": cfg.TRAINER.DGPDL.N_DSTKN
                      }
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, compound_prompts_text):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass
        combined = [x, compound_prompts_text, 0]  # third argument is the counter which denotes depth of prompt
        outputs = self.transformer(combined)
        x = outputs[0]  # extract the x back from here
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, device, classnames, clip_model):
        super().__init__()
        self.device = device
        n_cls = len(classnames)
        n_dactx = cfg.TRAINER.DGPDL.N_DACTX
        n_dstkn = cfg.TRAINER.DGPDL.N_DSTKN
        ctx_init = cfg.TRAINER.DGPDL.CTX_INIT
        L = cfg.TRAINER.DGPDL.L
        self.W = cfg.TRAINER.DGPDL.W

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vis_dim = clip_model.visual.ln_post.weight.shape[0]  ## vision_width
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        # Default is 1, which is compound shallow prompting
        assert cfg.TRAINER.DGPDL.PROMPT_DEPTH >= 1, "For DGPDL, PROMPT_DEPTH should be >= 1"
        self.compound_prompts_depth = cfg.TRAINER.DGPDL.PROMPT_DEPTH  # max=12, but will create 11 such shared prompts
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and (n_dactx) <= 4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_dactx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_dactx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_dactx)
        self.ctx = nn.Parameter(ctx_vectors)
        print('DGPDL design: Domain-Guided Prompt Distribution Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of DGPDL context words (tokens): {n_dactx}")

        # These below parameters related to the domain-specific prompts (DSPrompts) in vision branch.
        self.musigs, self.map_musigs, self.weight_musigs, self.embeddings_vis = {}, {}, {}, {}
        bases_mu = torch.empty(L, vis_dim, dtype=dtype)   # [L, vis_dim]
        nn.init.normal_(bases_mu, std=0.02)
        self.bases_mu = nn.Parameter(bases_mu)#.to(device)
        bases_sig = torch.empty(L, vis_dim, dtype=dtype)  # [L, vis_dim]
        nn.init.normal_(bases_sig, std=0.02)
        self.bases_sig = nn.Parameter(bases_sig)#.to(device)
        # Use for Getting prompted parameters.
        self.attn_mu = Attention_base2map(vis_dim, qkv_bias=True)
        self.attn_sig = Attention_base2map(vis_dim, qkv_bias=True)

        # Also make corresponding projection layers from vision to text branch for each prompt.
        self.proj_v2t = nn.Linear(vis_dim, ctx_dim)
        single_layer = nn.Linear(vis_dim, ctx_dim)
        self.compound_prompt_v2tProjections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        # These below parameters related to the text prompts
        # Define the compound prompts for the deeper layers
        # Minimum can be 1, which defaults to shallow DGPDL compound test prompts
        self.compound_prompts_text = nn.ParameterList(
            [nn.Parameter(torch.empty(n_dactx, ctx_dim)) for _ in range(self.compound_prompts_depth - 1)])
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)  # (n_cls, n_tkn, ctx_dim)
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_dactx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.vis_dim = vis_dim
        self.ctx_dim = ctx_dim
        self.n_dactx = n_dactx
        self.n_dstkn = n_dstkn
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens

    def AdaIN(self, pac_token, prompted_mu=None, prompted_sig=None):
        """
        :param pac_token:    [B, N, vis_dim]==[1, 196, 768]
        :param prompted_mu:  [B, vis_dim, 1, 1]
        :param prompted_sig: [B, vis_dim, 1, 1]
        :return: [mu, sig] or prompted_pac_token
        """
        [b, n, c] = pac_token.shape
        pac_tmp = torch.unsqueeze(pac_token.transpose(1, 2), dim=-1)
        pac_token = pac_tmp.reshape((pac_tmp.shape[0], pac_tmp.shape[1],) + tuple((14, 14)))
        mu = pac_token.mean(dim=[2, 3], keepdim=True)  # compute instance mean
        var = pac_token.var(dim=[2, 3], keepdim=True)  # compute instance variance
        sig = (var + 1e-6).sqrt()  # compute instance standard deviation
        mu, sig = mu.detach(), sig.detach()  # block gradients
        if prompted_mu is not None:
            prompted_mu = prompted_mu.permute(0, 2, 1).unsqueeze(-1)
            prompted_sig = prompted_sig.permute(0, 2, 1).unsqueeze(-1)
            normed = (pac_token - mu) / sig
            prompted_pac_token = normed * prompted_sig + prompted_mu
            prompted_pac_token = prompted_pac_token.flatten(2).transpose(1, 2)
            return prompted_pac_token
        return mu.view(b, c), sig.view(b, c)

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )
        return prompts

    def forward(self, patch_embedding=None, map_musigs=None, counter=-1):
        if patch_embedding is not None:
            # DSPrompts
            mu, sig = self.AdaIN(patch_embedding)                     # [B, vis_dim]
            map_mu, weight_mu = self.attn_mu(mu, self.bases_mu)       # [B, 1, vis_dim]
            map_sig, weight_sig = self.attn_sig(sig, self.bases_sig)  # [B, 1, vis_dim]
            # map_mu, weight_mu = torch.mean(self.bases_mu, dim=0).unsqueeze(0).unsqueeze(0), None
            # map_sig, weight_sig = torch.mean(self.bases_sig, dim=0).unsqueeze(0).unsqueeze(0), None
            ds_prompt_vis = torch.cat([map_mu, map_sig], dim=1)                   # [B, 2, vis_dim]
            prompted_patch = self.AdaIN(patch_embedding, prompted_mu=map_mu, prompted_sig=map_sig)
            self.musigs[counter + 1] = [mu, sig]
            self.map_musigs[counter + 1] = [map_mu, map_sig]
            self.weight_musigs[counter + 1] = [weight_mu, weight_sig]
            self.embeddings_vis[counter + 1] = [patch_embedding, prompted_patch]
            prompts_vision = ds_prompt_vis
        else:
            prompts_vision = None

        if counter == -1:  # the shallow layer
            prefix = self.token_prefix
            suffix = self.token_suffix
            ctx_text = self.ctx
            bias = torch.sum(self.proj_v2t(ds_prompt_vis), dim=1)               # (1, ctx_dim)
            ctx_shifted = ctx_text + bias                                       # (n_ctx, ctx_dim)
            ctx_shifted = ctx_shifted.unsqueeze(0).expand(self.n_cls, -1, -1)   # (n_cls, n_ctx, ctx_dim)
            prompts_text = self.construct_prompts(ctx_shifted, prefix, suffix)  # (n_cls, n_tkn, ctx_dim)
        else:  # the deeper layers
            ds_prompt_vis = torch.cat(map_musigs[counter], dim=1)
            ctx_text = self.compound_prompts_text[counter]
            bias = torch.sum(self.compound_prompt_v2tProjections[counter](ds_prompt_vis), dim=1)  # (1, ctx_dim)
            ctx_shifted = ctx_text + bias  # (n_ctx, ctx_dim)
            prompts_text = ctx_shifted.unsqueeze(0).expand(self.n_cls, -1, -1)  # (n_cls, n_ctx, ctx_dim)

        return prompts_text, prompts_vision  # pass here original, as for visual 768 is required


class CustomCLIP(nn.Module):
    def __init__(self, cfg, device, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, device, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.n_dactx = self.prompt_learner.n_dactx
        self.n_dstkn = self.prompt_learner.n_dstkn
        self.vis_dim = self.prompt_learner.vis_dim
        self.W = self.prompt_learner.W
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.device = device
        self.clip_model = clip_model
        self.mmd_loss_fn = MMD_loss(kernel_mul=2.0, kernel_num=5)
        self.cos = torch.nn.CosineSimilarity(dim=1, eps=1e-07)

    def total_loss(self, musigs, bases_musigs, map_musigs, weight_musigs, embeddings):
        ## bases_mu, bases_sig
        [bases_mu, bases_sig] = bases_musigs
        loss_orth_mu = orthogonal_loss(bases_mu)
        loss_orth_sig = orthogonal_loss(bases_sig)
        loss_diss_mu = dissimilar_loss(bases_mu)
        loss_diss_sig = dissimilar_loss(bases_sig)
        loss_bases = loss_orth_mu + loss_orth_sig + loss_diss_mu + loss_diss_sig

        loss_mmd, loss_cos, loss_mse = 0, 0, 0
        for counter in musigs:
            [weight_mu, weight_sig] = weight_musigs[counter]
            [mu, sig] = musigs[counter]
            [map_mu, map_sig] = map_musigs[counter]
            loss_mmd += self.mmd_loss_fn(mu, map_mu.squeeze(1))
            loss_mmd += self.mmd_loss_fn(sig, map_sig.squeeze(1))
            # loss_cos += 1.0 - torch.mean(self.cos(mu, map_mu))
            # loss_cos += 1.0 - torch.mean(self.cos(sig, map_sig))
            [patch_embedding, prompted_patch] = embeddings[counter]
            loss_mse += F.mse_loss(patch_embedding, prompted_patch, reduction='mean')
        loss_mmd /= (counter + 1)
        loss_cos /= (counter + 1)
        loss_mse /= (counter + 1)
        # print('loss_bases, loss_cos, loss_mse', loss_bases, loss_cos, loss_mse)
        return loss_bases*1.0 + loss_mmd*0.0001 + loss_mse*0.1

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        with torch.no_grad():
            patch_embedding = self.image_encoder.conv1(image.type(self.dtype))
            patch_embedding = patch_embedding.reshape(patch_embedding.shape[0], patch_embedding.shape[1], -1)
            patch_embedding = patch_embedding.permute(0, 2, 1)
            patch_embedding = patch_embedding + self.image_encoder.positional_embedding[1:, :].to(patch_embedding.dtype)

        prompts_text, prompts_vision = self.prompt_learner(patch_embedding)
        image_features = self.image_encoder(image.type(self.dtype), prompts_vision, self.prompt_learner)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        text_features = self.text_encoder(prompts_text, tokenized_prompts, self.prompt_learner)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        if self.prompt_learner.training:
            loss_constraint = self.total_loss(
                self.prompt_learner.musigs,
                [self.prompt_learner.bases_mu, self.prompt_learner.bases_sig],
                self.prompt_learner.map_musigs,
                self.prompt_learner.weight_musigs,
                self.prompt_learner.embeddings_vis)
            return logits, F.cross_entropy(logits, label) + loss_constraint
        return logits


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


@TRAINER_REGISTRY.register()
class DGPDL(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.DGPDL.PREC in ["fp16", "fp32", "amp"]

    def build_data_loader(self):
        """Create essential data-related attributes.
        A re-implementation of this method must create the
        same attributes (self.dm is optional).
        """
        dataset = build_dataset(self.cfg)
        self.train_loader_x = dataset.train_loader
        self.val_loader = dataset.dev_loader
        self.test_loader = dataset.test_loader
        self.lab2cname = dataset.lab2cname
        self.classnames = dataset.classnames
        self.domainnames = dataset.domainnames

    def build_model(self):
        cfg = self.cfg
        self.device = get_default_device(cfg)
        self.prec = cfg.TRAINER.DGPDL.PREC
        use_amp = self.prec == "amp" and self.device.type == "cuda"
        if self.prec == "amp" and not use_amp:
            print("AMP is only enabled for CUDA; using fp32 on this device.")
            self.prec = "fp32"
        print(f"Using device: {self.device}")

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        if self.prec == "fp32" or self.prec == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, self.device, self.classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"
        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # NOTE: only give prompt_learner to the optimizer
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if use_amp else None
        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        # device_count = torch.cuda.device_count()
        # if device_count > 1:
        #     print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
        #     self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        XY_R, XY_L, XY_D = self.parse_batch_train(batch)
        model, optim, scaler = self.model, self.optim, self.scaler

        if self.prec == "amp" and self.device.type == "cuda":
            with autocast_context(self.device, True):
                logit, loss = model(XY_R, XY_L)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            logit, loss = model(XY_R, XY_L)
            optim.zero_grad()
            loss.backward()
            optim.step()

        loss_summary = {
            "loss": loss.item(),
            "acc": cross_entropy(logit, XY_L)[0]
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def model_inference(self, batch):
        logits = []
        with autocast_context(self.device, self.prec == "amp"):
            for idx, XY_R in enumerate(batch):
                logit = self.model(XY_R)
                logits.append(logit)
        logit = sum(logits) / len(logits)
        return logit

    def parse_batch_train(self, batch):
        X_R, X_L, X_D = batch['X_R'].to(self.device), batch['X_L'].to(self.device), batch['X_D'].to(self.device)
        Y_R, Y_L, Y_D = batch['Y_R'].to(self.device), batch['Y_L'].to(self.device), batch['Y_D'].to(self.device)

        XY_R = torch.cat([X_R, Y_R], dim=0)
        XY_L = torch.cat([X_L, Y_L], dim=0)
        XY_D = torch.cat([X_D, Y_D], dim=0)
        i = torch.randint(0, len(XY_L), (1,)).item()
        XY_R, XY_L, XY_D = XY_R[i:i + 1], XY_L[i:i + 1], XY_D[i:i + 1]
        return XY_R, XY_L, XY_D

    def parse_batch_test(self, batch):
        frame1, frame2, label, path = \
            batch['frame1'].to(self.device), batch['frame2'].to(self.device), \
            batch['label'].to(self.device), batch['path']
        return [frame1, frame2], label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return
        names = self.get_model_names()
        # By default, the best model is loaded
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)
        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]
            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]
            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)
