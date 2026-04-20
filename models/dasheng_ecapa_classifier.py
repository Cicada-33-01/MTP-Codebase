import torch
import torch.nn as nn
import torch.nn.functional as F
from speechbrain.lobes.features import Fbank
from transformers import AutoModel, AutoFeatureExtractor
from ecapa_tdnn_recxi import ECAPA_TDNN_RecXi
from recxi_aggregation import speaker_preserving_loss

class DashengECAPARecXi(nn.Module):

    def __init__(
        self,
        dasheng_model,
        dasheng_extractor,
        emb_dim_speaker=192,
        hidden_dim=128,
        dropout=0.3,
        weight_dasheng=1.0,
        weight_speaker=1.0,
        recxi_hidden_dim=512,
        recxi_num_transitions=8,
    ):
        super().__init__()

        self.dasheng = dasheng_model
        self.extractor = dasheng_extractor
        self.weight_dasheng = weight_dasheng
        self.weight_speaker = weight_speaker

        self.fbank = Fbank(n_mels=80)

        self.speaker_encoder = ECAPA_TDNN_RecXi(
            input_size=80,
            lin_neurons=emb_dim_speaker,
            recxi_hidden_dim=recxi_hidden_dim,
            recxi_num_transitions=recxi_num_transitions,
        )

        with torch.no_grad():
            dummy_wave = torch.zeros(1, 16000).to(next(dasheng_model.parameters()).device)
            feats = self.extractor(
                dummy_wave.cpu().numpy(), 
                sampling_rate=16000, 
                return_tensors="pt"
            )
            for k in feats:
                feats[k] = feats[k].to(dummy_wave.device)
            out = self.dasheng(**feats)

            if hasattr(out, "last_hidden_state"):
                emb_dim_dasheng = out.last_hidden_state.shape[-1]
            elif hasattr(out, "hidden_states"):
                emb_dim_dasheng = out.hidden_states.shape[-1]
            else:
                raise RuntimeError("Cannot infer Dasheng embedding dimension.")

        self.emb_dim_dasheng = emb_dim_dasheng
        self.emb_dim_speaker = emb_dim_speaker

        print(f"[DashengECAPARecXi] Dasheng dim: {emb_dim_dasheng}, Speaker dim: {emb_dim_speaker}")

        self.classifier = nn.Sequential(
            nn.Linear(emb_dim_dasheng + emb_dim_speaker, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, waveforms, return_components=False):
        device = waveforms.device

        feats = self.extractor(
            waveforms.cpu().numpy(), 
            sampling_rate=16000, 
            return_tensors="pt"
        )
        for k in feats:
            feats[k] = feats[k].to(device)

        out = self.dasheng(**feats)

        if hasattr(out, "last_hidden_state"):
            dasheng_emb = out.last_hidden_state.mean(dim=1)
        elif hasattr(out, "hidden_states"):
            dasheng_emb = out.hidden_states.mean(dim=1)
        else:
            raise RuntimeError("Dasheng output missing hidden states")

        mel_feats = self.fbank(waveforms)

        if return_components:
            speaker_emb, phi_final, phi_tilde_final, phi_tilde_lin = self.speaker_encoder(
                mel_feats, 
                return_components=True
            )
        else:
            speaker_emb = self.speaker_encoder(mel_feats)

        dasheng_emb = F.normalize(dasheng_emb, dim=1) * self.weight_dasheng
        speaker_emb = F.normalize(speaker_emb, dim=1) * self.weight_speaker

        combined = torch.cat([dasheng_emb, speaker_emb], dim=1)

        logits = self.classifier(combined).squeeze(-1)

        if return_components:
            return logits, phi_final, phi_tilde_final, phi_tilde_lin

        return logits

class RecXiCombinedLoss(nn.Module):

    def __init__(self, alpha=1.0, beta=0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.cls_criterion = nn.BCEWithLogitsLoss()

    def forward(self, logits, labels, phi_tilde_final, phi_tilde_lin):
        cls_loss = self.cls_criterion(logits, labels)

        ssp_loss = speaker_preserving_loss(phi_tilde_final, phi_tilde_lin)

        total_loss = self.alpha * cls_loss + self.beta * ssp_loss

        return total_loss, cls_loss, ssp_loss
