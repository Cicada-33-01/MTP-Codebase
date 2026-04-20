import random
from typing import Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import fairseq


___author__ = "Hemlata Tak"
__email__ = "tak@eurecom.fr"

############################
## FOR fine-tuned SSL MODEL WITH MULTI-LAYER EXTRACTION
############################


class SSLModel(nn.Module):
    def __init__(self, device):
        super(SSLModel, self).__init__()
        
        cp_path = 'xlsr2_300m.pt'   # Change the pre-trained XLSR model path. 
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([cp_path])
        self.model = model[0]
        self.device = device
        self.out_dim = 1024
        
        # Layer indices for extraction (0-indexed in fairseq)
        self.timbre_layer = 5    # Layer 5 for timbre (acoustic features)
        self.prosody_layer = 14  # Layer 14 for prosody (phonetic/rhythmic features)
        # Final layer will be extracted from the default output

        # Freeze all parameters of the wav2vec2 model
        for param in self.model.parameters():
            param.requires_grad = False

        return

    def extract_feat(self, input_data):
        """
        Extract features from multiple layers:
        - timbre: layer 5 (acoustic/spectral)
        - prosody: layer 14 (phonetic/rhythmic)
        - content: final layer (semantic/content)
        
        Returns:
            dict with keys 'timbre', 'prosody', 'content'
            Each shape: [batch, length, dim=1024]
        """
        # put the model to GPU if it not there
        if next(self.model.parameters()).device != input_data.device \
           or next(self.model.parameters()).dtype != input_data.dtype:
            self.model.to(input_data.device, dtype=input_data.dtype)
            self.model.eval()  # Set to eval mode since it's frozen

        with torch.no_grad():  # Ensure no gradients are computed
            # input should be in shape (batch, length)
            if input_data.ndim == 3:
                input_tmp = input_data[:, :, 0]
            else:
                input_tmp = input_data
            
            # Use hooks method - most reliable across fairseq versions
            layer_outputs = {}
            
            def get_activation(name):
                def hook(module, input, output):
                    # Transformer layers output (hidden_states, attention) or just hidden_states
                    if isinstance(output, tuple):
                        # Output is (hidden_states, attention_weights)
                        hidden = output[0]
                    else:
                        hidden = output
                    
                    # Check shape and transpose if needed
                    # Fairseq uses [time, batch, dim], we want [batch, time, dim]
                    if hidden.dim() == 3:
                        if hidden.size(1) == input_tmp.size(0):
                            # Already [time, batch, dim]
                            layer_outputs[name] = hidden.transpose(0, 1)
                        else:
                            # Already [batch, time, dim]
                            layer_outputs[name] = hidden
                    else:
                        layer_outputs[name] = hidden
                return hook
            
            # Register hooks on the encoder layers
            handles = []
            try:
                # Access encoder layers
                encoder_layers = self.model.encoder.layers
                
                # Register hooks for timbre and prosody layers
                handles.append(
                    encoder_layers[self.timbre_layer].register_forward_hook(
                        get_activation('timbre')
                    )
                )
                handles.append(
                    encoder_layers[self.prosody_layer].register_forward_hook(
                        get_activation('prosody')
                    )
                )
                
                # Forward pass through the model (this triggers hooks)
                result = self.model(input_tmp, mask=False, features_only=True)
                
                # Get final output (content)
                if isinstance(result, dict):
                    content_emb = result['x']
                else:
                    content_emb = result
                
                # Ensure content_emb has correct shape [batch, seq_len, dim]
                if content_emb.dim() == 3 and content_emb.size(0) != input_tmp.size(0):
                    content_emb = content_emb.transpose(0, 1)
                
                # Get intermediate layer outputs from hooks
                timbre_emb = layer_outputs.get('timbre', content_emb)
                prosody_emb = layer_outputs.get('prosody', content_emb)
                
            finally:
                # Always remove hooks
                for handle in handles:
                    handle.remove()
            
            # Ensure all embeddings have the same sequence length
            # Use content (final layer) as reference
            batch_size = content_emb.size(0)
            target_seq_len = content_emb.size(1)
            embed_dim = content_emb.size(2)
            
            # Check and align timbre
            if timbre_emb.size(1) != target_seq_len:
                timbre_emb = F.interpolate(
                    timbre_emb.transpose(1, 2),  # [batch, dim, time]
                    size=target_seq_len,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)  # [batch, time, dim]
            
            # Check and align prosody
            if prosody_emb.size(1) != target_seq_len:
                prosody_emb = F.interpolate(
                    prosody_emb.transpose(1, 2),  # [batch, dim, time]
                    size=target_seq_len,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)  # [batch, time, dim]
            
            return {
                'timbre': timbre_emb,      # [batch, length, 1024]
                'prosody': prosody_emb,    # [batch, length, 1024]
                'content': content_emb     # [batch, length, 1024]
            }


class TemporalStatisticsPooling(nn.Module):
    """
    Temporal Statistics Pooling (TSTP)
    Computes mean and standard deviation across the temporal dimension.
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        """
        Args:
            x: [batch, time, dim]
        Returns:
            pooled: [batch, dim*2] (mean and std concatenated)
        """
        # Compute mean and std across time dimension
        mean = torch.mean(x, dim=1)  # [batch, dim]
        std = torch.sqrt(torch.var(x, dim=1) + 1e-8)  # [batch, dim]
        
        # Concatenate mean and std
        pooled = torch.cat([mean, std], dim=1)  # [batch, dim*2]
        
        return pooled


class EmbeddingProjection(nn.Module):
    """
    Projects wav2vec2 embeddings using TSTP pooling followed by BN + ReLU + Linear
    """
    def __init__(self, input_dim=1024, output_dim=256):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # TSTP pooling
        self.tstp = TemporalStatisticsPooling()
        
        # After TSTP: input_dim * 2 (mean + std)
        tstp_output_dim = input_dim * 2
        
        # Projection: BN -> ReLU -> Linear
        self.projection = nn.Sequential(
            nn.BatchNorm1d(tstp_output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(tstp_output_dim, output_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: [batch, time, input_dim]
        Returns:
            projected: [batch, output_dim]
        """
        # Apply TSTP
        pooled = self.tstp(x)  # [batch, input_dim*2]
        
        # Project to output dimension
        projected = self.projection(pooled)  # [batch, output_dim]
        
        return projected


class SelfAttentionFusion(nn.Module):
    """
    Self-attention based fusion for timbre, prosody, and content embeddings.
    Each embedding is first processed with TSTP + projection to reduce dimensions.
    Then self-attention is applied to fuse the three streams.
    """
    def __init__(self, 
                 input_dim=1024, 
                 timbre_dim=256, 
                 prosody_dim=256, 
                 content_dim=512,
                 num_heads=8, 
                 dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.timbre_dim = timbre_dim
        self.prosody_dim = prosody_dim
        self.content_dim = content_dim
        
        # Projection modules for each embedding type
        self.timbre_proj = EmbeddingProjection(input_dim, timbre_dim)
        self.prosody_proj = EmbeddingProjection(input_dim, prosody_dim)
        self.content_proj = EmbeddingProjection(input_dim, content_dim)
        
        # Total dimension after projection
        total_dim = timbre_dim + prosody_dim + content_dim
        
        # Learnable type embeddings (now for the projected dimensions)
        self.timbre_token = nn.Parameter(torch.randn(1, timbre_dim))
        self.prosody_token = nn.Parameter(torch.randn(1, prosody_dim))
        self.content_token = nn.Parameter(torch.randn(1, content_dim))
        
        # Project each to a common dimension for attention
        self.common_dim = max(timbre_dim, prosody_dim, content_dim)
        self.to_common_timbre = nn.Linear(timbre_dim, self.common_dim)
        self.to_common_prosody = nn.Linear(prosody_dim, self.common_dim)
        self.to_common_content = nn.Linear(content_dim, self.common_dim)
        
        # Multi-head self-attention (on common dimension)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=self.common_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(self.common_dim)
        self.norm2 = nn.LayerNorm(self.common_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(self.common_dim, self.common_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.common_dim * 2, self.common_dim),
            nn.Dropout(dropout)
        )
        
        # Project back to original dimensions after attention
        self.from_common_timbre = nn.Linear(self.common_dim, timbre_dim)
        self.from_common_prosody = nn.Linear(self.common_dim, prosody_dim)
        self.from_common_content = nn.Linear(self.common_dim, content_dim)
        
        # Final output dimension is the concatenation of all three
        self.output_dim = total_dim
        
    def forward(self, timbre, prosody, content):
        """
        Args:
            timbre: [batch, time, input_dim]
            prosody: [batch, time, input_dim]
            content: [batch, time, input_dim]
        
        Returns:
            fused: [batch, timbre_dim + prosody_dim + content_dim]
        """
        batch_size = timbre.size(0)
        
        # Step 1: TSTP pooling + projection for each embedding
        timbre_emb = self.timbre_proj(timbre)      # [batch, timbre_dim]
        prosody_emb = self.prosody_proj(prosody)   # [batch, prosody_dim]
        content_emb = self.content_proj(content)   # [batch, content_dim]
        
        # Step 2: Add type-specific tokens
        timbre_emb = timbre_emb + self.timbre_token.expand(batch_size, -1)
        prosody_emb = prosody_emb + self.prosody_token.expand(batch_size, -1)
        content_emb = content_emb + self.content_token.expand(batch_size, -1)
        
        # Step 3: Project to common dimension for attention
        timbre_common = self.to_common_timbre(timbre_emb)    # [batch, common_dim]
        prosody_common = self.to_common_prosody(prosody_emb) # [batch, common_dim]
        content_common = self.to_common_content(content_emb) # [batch, common_dim]
        
        # Step 4: Stack for self-attention
        # Add sequence dimension: [batch, 1, common_dim] -> [batch, 3, common_dim]
        stacked = torch.stack([timbre_common, prosody_common, content_common], dim=1)
        
        # Step 5: Self-attention across the three embeddings
        attn_out, attn_weights = self.self_attn(
            query=stacked,
            key=stacked,
            value=stacked
        )
        
        # Residual connection + norm
        stacked = self.norm1(stacked + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(stacked)
        stacked = self.norm2(stacked + ffn_out)
        
        # Step 6: Split back into three components
        timbre_attn = stacked[:, 0, :]   # [batch, common_dim]
        prosody_attn = stacked[:, 1, :]  # [batch, common_dim]
        content_attn = stacked[:, 2, :]  # [batch, common_dim]
        
        # Step 7: Project back to original dimensions
        timbre_out = self.from_common_timbre(timbre_attn)    # [batch, timbre_dim]
        prosody_out = self.from_common_prosody(prosody_attn) # [batch, prosody_dim]
        content_out = self.from_common_content(content_attn) # [batch, content_dim]
        
        # Step 8: Concatenate all three
        fused = torch.cat([timbre_out, prosody_out, content_out], dim=1)
        # [batch, timbre_dim + prosody_dim + content_dim]
        
        return fused


#---------AASIST back-end------------------------#
''' Jee-weon Jung, Hee-Soo Heo, Hemlata Tak, Hye-jin Shim, Joon Son Chung, Bong-Jin Lee, Ha-Jin Yu and Nicholas Evans. 
    AASIST: Audio Anti-Spoofing Using Integrated Spectro-Temporal Graph Attention Networks. 
    In Proc. ICASSP 2022, pp: 6367--6371.'''


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x):
        '''
        x   :(#bs, #node, #dim)
        '''
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x)

        # projection
        x = self._project(x, att_map)

        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map(self, x):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)
        att_map = torch.matmul(att_map, self.att_weight)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x1, x2, master=None):
        '''
        x1  :(#bs, #node, #dim)
        x2  :(#bs, #node, #dim)
        '''
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        
        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)
        
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
            
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x, num_type1, num_type2)
        
        # directional edge for master node
        master = self._update_master(x, master)
        
        # projection
        x = self._project(x, att_map)
        
        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)
        
        return x1, x2, master

    def _update_master(self, x, master):
        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)
        return master

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))
        att_map = torch.matmul(att_map, self.att_weightM)

        # apply temperature
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)

        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)

        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)

        att_map = att_board

        # apply temperature
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(self, x, master, att_map):
        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: Union[float, int]):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()
        self.in_dim = in_dim

    def forward(self, h):
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)
        new_h = self.top_k_graph(scores, h, self.k)
        return new_h

    def top_k_graph(self, scores, h, k):
        """
        args
        =====
        scores: attention-based weights (#bs, #node, 1)
        h: graph data (#bs, #node, #dim)
        k: ratio of remaining nodes, (float)
        returns
        =====
        h: graph pool applied data (#bs, #node', #dim)
        """
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)

        h = h * scores
        h = torch.gather(h, 1, idx)
        return h


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(1, 1),
                               stride=1)
        self.selu = nn.SELU(inplace=True)

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(0, 1),
                               stride=1)

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)
        else:
            self.downsample = False

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        out = self.conv1(x)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)
        
        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        return out


class Model(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.device = device
        
        # AASIST parameters
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        pool_ratios = [0.5, 0.5, 0.5, 0.5]
        temperatures = [2.0, 2.0, 100.0, 100.0]

        ####
        # Create network wav2vec 2.0 with multi-layer extraction
        ####
        self.ssl_model = SSLModel(self.device)
        
        # Self-attention fusion module with TSTP pooling
        # Output: timbre(256) + prosody(256) + content(512) = 1024
        self.fusion_module = SelfAttentionFusion(
            input_dim=self.ssl_model.out_dim,  # 1024 from wav2vec2
            timbre_dim=256,
            prosody_dim=256,
            content_dim=512,
            num_heads=8,
            dropout=0.1
        )
        
        # Linear projection after fusion
        # Fusion output is now [batch, 1024] instead of [batch, time, 1024]
        self.LL = nn.Linear(self.fusion_module.output_dim, 128)

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        # RawNet2 encoder
        self.encoder = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])))

        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
        )
        
        # position encoding
        self.pos_S = nn.Parameter(torch.randn(1, 42, filts[-1][-1]))
        
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        
        # Graph module
        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[1])
        # HS-GAL layer 
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])

        # Graph pooling layers
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        
        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x):
        #-------Multi-layer Wav2vec extraction with frozen weights----------------------##
        # Extract timbre (layer 5), prosody (layer 14), and content (final layer)
        # print(f"\n=== FORWARD PASS DEBUG ===")
        # print(f"Input shape: {x.shape}")  # Expected: [bs, audio_len, 1] or [bs, audio_len]
        
        ssl_features = self.ssl_model.extract_feat(x.squeeze(-1))
        
        timbre_feat = ssl_features['timbre']    # [bs, frame_number, 1024]
        prosody_feat = ssl_features['prosody']  # [bs, frame_number, 1024]
        content_feat = ssl_features['content']  # [bs, frame_number, 1024]
        
        # print(f"After wav2vec2 extraction:")
        # print(f"  Timbre:  {timbre_feat.shape}")
        # print(f"  Prosody: {prosody_feat.shape}")
        # print(f"  Content: {content_feat.shape}")
        
        #-------TSTP pooling + Self-attention fusion of the three embeddings-----------##
        # Fusion now outputs [bs, 1024] after TSTP pooling
        fused_feat = self.fusion_module(timbre_feat, prosody_feat, content_feat)
        # print(f"After fusion: {fused_feat.shape}")  # Expected: [bs, 1024]
        
        # Project fused features
        x = self.LL(fused_feat)  # [bs, 128]
        # print(f"After LL projection: {x.shape}")  # Expected: [bs, 128]
        
        # Reshape for compatibility with AASIST encoder
        # The encoder processes spectro-temporal features with shape [bs, channels, freq, time]
        # Original flow: [bs, time, 128] -> transpose -> [bs, 128, time] -> unsqueeze -> [bs, 1, 128, time]
        # After TSTP we have [bs, 128], we need to create [bs, 1, freq, time] structure
        
        # Create pseudo-spectro-temporal structure
        # We'll create [bs, 1, 42, 128] where 42 is freq bins and 128 is time
        x = x.unsqueeze(1).unsqueeze(1)  # [bs, 1, 1, 128]
        x = x.expand(-1, -1, 42, -1)  # [bs, 1, 42, 128] - 42 freq bins, 128 time steps
        # print(f"After reshape for encoder: {x.shape}")  # Expected: [bs, 1, 42, 128]
        
        # No max pooling needed - we already have the right size

        # RawNet2-based encoder
        x = self.encoder(x)
        # print(f"After encoder: {x.shape}")  # Should be: [bs, 64, freq', time']
        
        x = self.first_bn1(x)
        x = self.selu(x)
        
        w = self.attention(x)
        # print(f"After attention module: {w.shape}")  # Should be: [bs, 64, freq', time']
        
        #------------SA for spectral feature-------------#
        w1 = F.softmax(w, dim=-1)
        # print(f"w1 shape: {w1.shape}")
        m = torch.sum(x * w1, dim=-1)
        # print(f"m shape after sum: {m.shape}")  # This should give us [bs, 64, freq']
        # print(f"m.transpose(1,2) shape: {m.transpose(1, 2).shape}")  # Should be [bs, freq', 64]
        # print(f"pos_S shape: {self.pos_S.shape}")  # Is [1, 42, 64]
        
        e_S = m.transpose(1, 2) + self.pos_S 
        
        # graph module layer
        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)
        
        #------------SA for temporal feature-------------#
        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
        e_T = m1.transpose(1, 2)
       
        # graph module layer
        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)
        
        # learnable master node
        master1 = self.master1.expand(x.size(0), -1, -1)
        master2 = self.master2.expand(x.size(0), -1, -1)

        # inference 1
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(
            out_T, out_S, master=self.master1)

        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        # inference 2
        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(
            out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        # Readout operation
        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)
        
        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        
        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)
        
        # print(f"Final output shape: {output.shape}")
        # print(f"=== END DEBUG ===\n")
        
        return output