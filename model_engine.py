"""MT2KD Audio Intelligence Engine (v2 Conformer).
Multi-Task Knowledge Distillation for Speech Recognition, 201-Class Audio Tagging, and Speaker Verification.
Supports both mt2kd_conformer_v2.pt (GroupNorm + BPE-500 + 201 classes) and fallback checkpoints.
"""
import io, json, os, time
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchaudio.models import Conformer

# --- Mel Filterbank & Feature Extraction ---
def sinusoid(T, d, dev):
    pos = torch.arange(T, device=dev)[:, None]
    ang = pos / (10000 ** (torch.arange(0, d, 2, device=dev)[None] / d))
    pe = torch.zeros(T, d, device=dev)
    pe[:, 0::2], pe[:, 1::2] = ang.sin(), ang.cos()
    return pe

def len_mask(lens, T):
    return torch.arange(T, device=lens.device)[None] < lens[:, None]

def masked_mean(x, lens):
    m = len_mask(lens, x.size(1)).unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)

class GPUFbank(nn.Module):
    """80-bin Log-Mel Filterbank with Per-Utterance Instance Norm."""
    def __init__(self, n_mels=80, sr=16000):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sr, n_fft=400, win_length=400, hop_length=160, n_mels=n_mels,
            f_min=20, f_max=7600, window_fn=torch.hamming_window
        )
    @torch.no_grad()
    def forward(self, wav, lens):
        x = (self.mel(wav) + 1e-6).log().transpose(1, 2)
        fl = (1 + lens // 160).clamp(max=x.size(1))
        m = len_mask(fl, x.size(1)).unsqueeze(-1)
        mu = (x * m).sum(1, keepdim=True) / fl[:, None, None].clamp(min=1)
        var = (((x - mu) ** 2) * m).sum(1, keepdim=True) / fl[:, None, None].clamp(min=1)
        return ((x - mu) / (var + 1e-5).sqrt()) * m, fl

class Subsample(nn.Module):
    """4x 2D Convolutional Subsampling (100 Hz -> 25 Hz) with SiLU (zero Dead ReLU!)."""
    def __init__(self, d=256, c=32, n_mels=80):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, 3, 2), nn.SiLU(),
            nn.Conv2d(c, c, 3, 2), nn.SiLU()
        )
        self.out = nn.Linear(c * (((n_mels - 3) // 2 + 1 - 3) // 2 + 1), d)
    def forward(self, x, lens):
        x = self.conv(x.unsqueeze(1))
        B, c, T, Fq = x.shape
        out_lens = (((lens - 3) // 2 + 1 - 3) // 2 + 1).clamp(min=1, max=T)
        return self.out(x.transpose(1, 2).reshape(B, T, c * Fq)), out_lens

class ASP(nn.Module):
    """Attentive Statistics Pooling (always runs in float32 to prevent FP16 overflow)."""
    def __init__(self, d=256, out=192, att=128):
        super().__init__()
        self.c1 = nn.Conv1d(d, att, 1)
        self.c2 = nn.Conv1d(att, d, 1)
        self.proj = nn.Linear(2 * d, out)
    def forward(self, x, lens):
        x = x.float()
        m = len_mask(lens, x.size(1))
        x_t = x.transpose(1, 2)
        a = self.c2(torch.tanh(self.c1(x_t))).masked_fill(~m[:, None], -1e9).softmax(-1)
        mu = (a * x_t).sum(-1)
        sd = ((a * x_t * x_t).sum(-1) - mu ** 2).clamp(min=1e-5).sqrt()
        return F.normalize(self.proj(torch.cat([mu, sd], -1)), p=2, dim=-1)

class ConformerStudent(nn.Module):
    """19.27M Parameter MT2KD Conformer Student with GroupNorm (Collapse-Proof!)."""
    def __init__(self, d=256, blocks=6, layers=2, heads=4, ffn=1024, kernel=15,
                 sv_block=3, sv_dim=192, n_at=527, w_dim=1536, use_group_norm=True):
        super().__init__()
        self.cfg = dict(d=d, blocks=blocks, layers=layers, heads=heads, ffn=ffn, kernel=kernel,
                        sv_block=sv_block, sv_dim=sv_dim, n_at=n_at, w_dim=w_dim,
                        use_group_norm=use_group_norm)
        self.d, self.sv_block, self.sv_dim = d, sv_block, sv_dim
        self.sub = Subsample(d)
        self.blocks = nn.ModuleList([
            Conformer(d, heads, ffn, layers, kernel, dropout=0.1, use_group_norm=use_group_norm)
            for _ in range(blocks)
        ])
        self.asr_proj = nn.Linear(d, w_dim)
        self.at_head  = nn.Linear(d, n_at)
        self.sv_pool  = ASP(d, sv_dim)

    def encode(self, fb, lens):
        x, lens = self.sub(fb, lens)
        T_orig = x.size(1)
        lens = lens.clamp(min=1, max=T_orig)
        T_max = int(lens.max().item())
        if T_max < T_orig:
            x = x[:, :T_max]
        x = x + sinusoid(x.size(1), self.d, x.device)
        mid = None
        for i, b in enumerate(self.blocks, 1):
            x, lens = b(x, lens)
            if i == self.sv_block:
                mid = x
        if T_max < T_orig:
            pad = (0, 0, 0, T_orig - T_max)
            x, mid = F.pad(x, pad), F.pad(mid, pad)
        return x, mid, lens

    def add_heads(self, vocab_size, n_task_at, n_spk):
        self.ctc     = nn.Linear(self.d, vocab_size)
        self.at_task = nn.Linear(self.d, n_task_at)
        self.spk_cls = nn.Linear(self.sv_dim, n_spk)

    def forward(self, fb, lens):
        h, mid, ol = self.encode(fb, lens)
        res = {
            "h": h, "mid": mid, "ol": ol,
            "asr_proj": self.asr_proj(h),
            "at_logits": masked_mean(self.at_head(h), ol),
            "spk_emb": self.sv_pool(mid, ol)
        }
        if hasattr(self, "ctc"):
            res["ctc_logits"] = self.ctc(h)
        if hasattr(self, "at_task"):
            res["at_task"] = masked_mean(self.at_task(h), ol)
        elif hasattr(self, "at41"):
            res["at_task"] = masked_mean(self.at41(h), ol)
        if hasattr(self, "spk_cls"):
            res["spk_logits"] = self.spk_cls(res["spk_emb"])
        return res

# Alias Student to ConformerStudent for compatibility
Student = ConformerStudent

def ctc_collapse(seq, blank=0):
    res, prev = [], None
    for tok in seq:
        if tok != prev:
            if tok != blank:
                res.append(tok)
            prev = tok
    return res

# --- MT2KD Inference Engine ---
class MT2KDEngine:
    def __init__(self, model_dir=None, device="cuda" if torch.cuda.is_available() else "cpu"):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), "model")
        self.device = device
        self.model_dir = model_dir
        
        # Prefer v5 checkpoint, then v2, fallback to original
        v5_path = os.path.join(model_dir, "mt2kd_conformer_v5.pt")
        v2_path = os.path.join(model_dir, "mt2kd_conformer_v2.pt")
        v1_path = os.path.join(model_dir, "mt2kd_model.pt")
        if os.path.exists(v5_path):
            ck_path = v5_path
            self.model_name = "MT2KD Conformer-v5 (Noise-Robust 19.1M Student)"
        elif os.path.exists(v2_path):
            ck_path = v2_path
            self.model_name = "MT2KD Conformer-v2 (Multi-Task Conformer)"
        else:
            ck_path = v1_path
            self.model_name = "MT2KD Conformer-v1 (Baseline Student)"
        
        bpe_path = os.path.join(model_dir, "bpe.model")
        labels_path = os.path.join(model_dir, "labels.json")
        
        print(f"[MT2KD Engine] Loading checkpoint: {os.path.basename(ck_path)} onto {device}...")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        heads = ck.get("heads", {})
        
        self.model = ConformerStudent(**cfg)
        self.sp = spm.SentencePieceProcessor(model_file=bpe_path)
        vocab_size = heads.get("vocab", self.sp.get_piece_size())
        n_at = heads.get("n_at", 201)
        n_spk = heads.get("n_spk", 235)
        
        self.model.add_heads(vocab_size, n_at, n_spk)
        self.model.load_state_dict(ck["model"], strict=False)
        self.model.to(device)
        self.model.eval()
        
        self.fbank = GPUFbank().to(device)
        
        # Load 201-class or 41-class labels
        raw_labels = json.load(open(labels_path)) if os.path.exists(labels_path) else {}
        if isinstance(raw_labels, dict):
            self.labels = {int(k): v for k, v in raw_labels.items()}
        elif isinstance(raw_labels, list):
            self.labels = {i: v for i, v in enumerate(raw_labels)}
        else:
            self.labels = {}
            
        print(f"[MT2KD Engine] Ready! Model params: {sum(p.numel() for p in self.model.parameters())/1e6:.2f}M | Labels: {len(self.labels)} classes")

    def load_audio(self, source, target_sr=16000):
        if isinstance(source, (str, os.PathLike)):
            sr, data = wavfile.read(source)
        elif isinstance(source, bytes):
            sr, data = wavfile.read(io.BytesIO(source))
        else:
            sr, data = wavfile.read(source)

        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype != np.float32:
            data = data.astype(np.float32)

        if len(data.shape) > 1:
            data = data.mean(axis=1)

        if sr != target_sr:
            num_samples = int(len(data) * target_sr / sr)
            data = signal.resample(data, num_samples).astype(np.float32)

        return torch.from_numpy(data)

    @torch.no_grad()
    def encode(self, wav_tensor):
        wav = wav_tensor.unsqueeze(0).to(self.device)
        lens = torch.tensor([wav.size(1)], device=self.device)
        fb, fl = self.fbank(wav, lens)
        out = self.model(fb, fl)
        return out

    @torch.no_grad()
    def transcribe(self, wav_source):
        w = self.load_audio(wav_source)
        out = self.encode(w)
        ctc_ids = out["ctc_logits"][0, :out["ol"][0]].argmax(-1).tolist()
        tokens = ctc_collapse(ctc_ids)
        return self.sp.decode(tokens)

    @torch.no_grad()
    def audio_tag(self, wav_source, top_k=5, threshold=0.10):
        w = self.load_audio(wav_source)
        out = self.encode(w)
        at_logits = out.get("at_task", out.get("at_logits"))[0]
        # Multi-label independent sigmoid probabilities
        probs = torch.sigmoid(at_logits)
        
        top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
        tags = []
        for prob, idx in zip(top_probs, top_indices):
            class_id = int(idx.item())
            class_name = self.labels.get(class_id, f"Class {class_id}")
            tags.append({
                "label": class_name,
                "score": round(float(prob.item()), 4)
            })
        return tags

    @torch.no_grad()
    def speaker_embedding(self, wav_source):
        w = self.load_audio(wav_source)
        out = self.encode(w)
        emb = out["spk_emb"][0].cpu().numpy().tolist()
        return emb

    @torch.no_grad()
    def verify(self, wav1_source, wav2_source, threshold=0.45):
        emb1 = np.array(self.speaker_embedding(wav1_source))
        emb2 = np.array(self.speaker_embedding(wav2_source))
        score = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8))
        return {
            "score": round(score, 4),
            "same_speaker": bool(score >= threshold),
            "threshold": threshold
        }

    @torch.no_grad()
    def analyze_all(self, wav_source):
        t0 = time.perf_counter()
        w = self.load_audio(wav_source)
        out = self.encode(w)
        
        # 1. ASR Transcription
        ctc_ids = out["ctc_logits"][0, :out["ol"][0]].argmax(-1).tolist()
        tokens = ctc_collapse(ctc_ids)
        transcript = self.sp.decode(tokens)
        
        # 2. Multi-Label Audio Tagging (Top 6 detected events across 201 classes)
        at_logits = out.get("at_task", out.get("at_logits"))[0]
        probs = torch.sigmoid(at_logits)
        top_probs, top_indices = torch.topk(probs, min(6, len(probs)))
        tags = []
        for prob, idx in zip(top_probs, top_indices):
            class_id = int(idx.item())
            class_name = self.labels.get(class_id, f"Class {class_id}")
            tags.append({
                "label": class_name,
                "score": round(float(prob.item()), 4)
            })

        # 3. 192-D L2-Normalized Speaker Verification Embedding
        emb = out["spk_emb"][0].cpu().numpy().tolist()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model": self.model_name,
            "latency_ms": latency_ms,
            "transcript": transcript,
            "tags": tags,
            "speaker": {"embedding": emb}
        }
