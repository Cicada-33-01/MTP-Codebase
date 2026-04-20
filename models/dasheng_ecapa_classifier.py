"""
Complete End-to-End Model: Dasheng + ECAPA-RecXi + Classifier

Combines:
- Dasheng audio embeddings (for content/acoustic modeling)
- ECAPA-TDNN with RecXi speaker embeddings (for speaker modeling)
- MLP classifier for spoofing detection

With proper RecXi self-supervision loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from speechbrain.lobes.features import Fbank
from transformers import AutoModel, AutoFeatureExtractor
from ecapa_tdnn_recxi import ECAPA_TDNN_RecXi
from recxi_aggregation import speaker_preserving_loss


class DashengECAPARecXi(nn.Module):
    """
    End-to-end spoofing detection model with RecXi
    
    Arguments
    ---------
    dasheng_model : transformers model
        Pre-trained Dasheng model
    dasheng_extractor : transformers feature extractor
        Dasheng feature extractor
    emb_dim_speaker : int
        Speaker embedding dimension from ECAPA-RecXi (default: 192)
    hidden_dim : int
        Hidden dimension for classifier
    dropout : float
        Dropout rate for classifier
    weight_dasheng : float
        Weight for Dasheng embedding normalization
    weight_speaker : float
        Weight for speaker embedding normalization
    recxi_hidden_dim : int
        Hidden dimension for RecXi content modeling
    recxi_num_transitions : int
        Number of transition matrices for RecXi
    """
    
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
        
        # Mel feature extractor for ECAPA
        self.fbank = Fbank(n_mels=80)
        
        # Build ECAPA-TDNN with RecXi
        self.speaker_encoder = ECAPA_TDNN_RecXi(
            input_size=80,
            lin_neurons=emb_dim_speaker,
            recxi_hidden_dim=recxi_hidden_dim,
            recxi_num_transitions=recxi_num_transitions,
        )
        
        # Infer Dasheng embedding dimension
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
        
        # Classifier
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
        """
        Forward pass
        
        Arguments
        ---------
        waveforms : torch.Tensor
            Input waveforms [batch, time]
        return_components : bool
            If True, return RecXi components for self-supervision loss
        
        Returns
        -------
        logits : torch.Tensor
            Classification logits [batch]
        (optional) phi_final : torch.Tensor
            Layer 1 precursor speaker (not used in Equation 26)
        (optional) phi_tilde_final : torch.Tensor
            Layer 3 disentangled speaker (φ̃ in Equation 26)
        (optional) phi_tilde_lin : torch.Tensor
            Linear disentanglement (φ̃_lin in Equation 26)
        """
        device = waveforms.device
        
        # ===== DASHENG EMBEDDING =====
        
        feats = self.extractor(
            waveforms.cpu().numpy(), 
            sampling_rate=16000, 
            return_tensors="pt"
        )
        for k in feats:
            feats[k] = feats[k].to(device)
        
        out = self.dasheng(**feats)
        
        if hasattr(out, "last_hidden_state"):
            dasheng_emb = out.last_hidden_state.mean(dim=1)  # [B, D_dasheng]
        elif hasattr(out, "hidden_states"):
            dasheng_emb = out.hidden_states.mean(dim=1)
        else:
            raise RuntimeError("Dasheng output missing hidden states")
        
        # ===== ECAPA-RECXI SPEAKER EMBEDDING =====
        
        # Extract mel features
        mel_feats = self.fbank(waveforms)  # [B, T, 80]
        
        # Get speaker embedding (with or without components)
        if return_components:
            speaker_emb, phi_final, phi_tilde_final, phi_tilde_lin = self.speaker_encoder(
                mel_feats, 
                return_components=True
            )
            # speaker_emb: [B, emb_dim_speaker]
        else:
            speaker_emb = self.speaker_encoder(mel_feats)  # [B, emb_dim_speaker]
        
        # ===== NORMALIZE AND CONCATENATE =====
        
        dasheng_emb = F.normalize(dasheng_emb, dim=1) * self.weight_dasheng
        speaker_emb = F.normalize(speaker_emb, dim=1) * self.weight_speaker
        
        combined = torch.cat([dasheng_emb, speaker_emb], dim=1)
        
        # ===== CLASSIFICATION =====
        
        logits = self.classifier(combined).squeeze(-1)  # [B]
        
        if return_components:
            # Return components for self-supervision loss
            # Note: phi_final not needed for Equation 26, but returned for completeness
            return logits, phi_final, phi_tilde_final, phi_tilde_lin
        
        return logits


class RecXiCombinedLoss(nn.Module):
    """
    Combined loss for RecXi training (Equation 27)
    
    L_total = α·L_cls + β·L_ssp
    
    where:
    - L_cls: Binary cross-entropy classification loss
    - L_ssp: Self-supervision speaker preserving loss (Equation 26)
    
    Arguments
    ---------
    alpha : float
        Weight for classification loss (paper uses 1.0)
    beta : float
        Weight for self-supervision loss (paper recommends 0.1)
    """
    
    def __init__(self, alpha=1.0, beta=0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.cls_criterion = nn.BCEWithLogitsLoss()
    
    def forward(self, logits, labels, phi_tilde_final, phi_tilde_lin):
        """
        Compute combined loss
        
        Arguments
        ---------
        logits : torch.Tensor
            Classification logits [batch]
        labels : torch.Tensor
            Ground truth labels [batch]
        phi_tilde_final : torch.Tensor
            Layer 3 disentangled speaker (from Gaussian inference) [batch, D]
        phi_tilde_lin : torch.Tensor
            Linear disentanglement φ̃_lin = φ - ρ [batch, D]
        
        Returns
        -------
        total_loss : torch.Tensor
            Combined loss
        cls_loss : torch.Tensor
            Classification loss component
        ssp_loss : torch.Tensor
            Self-supervision loss component
        """
        # Classification loss (Equation 27: L_cls)
        cls_loss = self.cls_criterion(logits, labels)
        
        # Self-supervision speaker preserving loss (Equation 26: L_ssp)
        ssp_loss = speaker_preserving_loss(phi_tilde_final, phi_tilde_lin)
        
        # Total loss (Equation 27)
        total_loss = self.alpha * cls_loss + self.beta * ssp_loss
        
        return total_loss, cls_loss, ssp_loss
