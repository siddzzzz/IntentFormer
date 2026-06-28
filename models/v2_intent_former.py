import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class IntentExtraction(nn.Module):
    def __init__(self, num_intents, d_model, num_heads):
        super().__init__()
        self.num_intents = num_intents
        self.intent_slots = nn.Parameter(torch.randn(1, num_intents, d_model))
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        
    def forward(self, context_memory, context_pad_mask=None):
        batch_size = context_memory.size(0)
        intents = self.intent_slots.expand(batch_size, -1, -1)
        
        attn_out, _ = self.cross_attn(query=intents, key=context_memory, value=context_memory, key_padding_mask=context_pad_mask)
        intents = self.ln1(intents + attn_out)
        
        attn_out, _ = self.self_attn(query=intents, key=intents, value=intents)
        intents = self.ln2(intents + attn_out)
        
        return intents

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, intents, causal_mask=None, pad_mask=None, bypass_cross_attn=False):
        attn_out, _ = self.self_attn(query=x, key=x, value=x, attn_mask=causal_mask, key_padding_mask=pad_mask, is_causal=True)
        x = self.ln1(x + self.dropout(attn_out))
        
        cross_attn_weights = None
        if not bypass_cross_attn:
            attn_out, cross_attn_weights = self.cross_attn(query=x, key=intents, value=intents)
            x = self.ln2(x + self.dropout(attn_out))
        
        ffn_out = self.ffn(x)
        x = self.ln3(x + self.dropout(ffn_out))
        
        return x, cross_attn_weights

class IntentFormerV2(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_intents=4, 
                 planner_layers=2, decoder_layers=4, num_heads=8, 
                 d_ff=1024, max_len=512, dropout=0.1, tie_weights=True):
        super().__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        
        planner_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, 
                                                   dim_feedforward=d_ff, dropout=dropout, 
                                                   batch_first=True)
        self.planner = nn.TransformerEncoder(planner_layer, num_layers=planner_layers)
        
        self.intent_extraction = IntentExtraction(num_intents, d_model, num_heads)
        
        # --- V2 Modification: Separate Prediction Heads ---
        # Very lightweight: just a single Linear layer to prevent the head from doing the planning
        self.prediction_heads = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_intents)
        ])
        
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(decoder_layers)
        ])
        
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        if tie_weights:
            self.lm_head.weight = self.embedding.weight
            
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, context_tokens, target_tokens, context_pad_mask=None, target_pad_mask=None):
        device = context_tokens.device
        
        context_emb = self.embedding(context_tokens) * math.sqrt(self.d_model)
        context_emb = self.pos_encoder(context_emb)
        context_emb = self.dropout(context_emb)
        
        planner_out = self.planner(context_emb, src_key_padding_mask=context_pad_mask)
        intents = self.intent_extraction(planner_out, context_pad_mask)
        
        # --- V2 Modification: Predict Semantic Future ---
        predicted_futures = []
        for i in range(intents.size(1)):
            pred = self.prediction_heads[i](intents[:, i, :]) # [batch, d_model]
            predicted_futures.append(pred.unsqueeze(1))
        predicted_futures = torch.cat(predicted_futures, dim=1) # [batch, num_intents, d_model]
            
        target_emb = self.embedding(target_tokens) * math.sqrt(self.d_model)
        target_emb = self.pos_encoder(target_emb)
        target_emb = self.dropout(target_emb)
        
        seq_len = target_emb.size(1)
        causal_mask = self.generate_square_subsequent_mask(seq_len).to(device)
        
        x = target_emb
        all_cross_attn_weights = []
        for block in self.decoder_blocks:
            x, weights = block(x, intents, causal_mask=causal_mask, pad_mask=target_pad_mask)
            if weights is not None:
                all_cross_attn_weights.append(weights)
            
        logits = self.lm_head(x)
        
        # x is [batch, target_len, d_model] — the decoder's final hidden states
        return logits, intents, predicted_futures, x

# --- V2 Semantic Target Encoder ---
class PlannerTargetEncoder(nn.Module):
    """
    A permanently frozen encoder with the exact same architecture as the 
    IntentFormer planner. Used to generate stationary semantic targets.
    """
    def __init__(self, vocab_size, d_model=256, num_layers=2, num_heads=8, d_ff=1024, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        
        planner_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, 
                                                   dim_feedforward=d_ff, dropout=dropout, 
                                                   batch_first=True)
        self.planner = nn.TransformerEncoder(planner_layer, num_layers=num_layers)
        
        self.apply(self._init_weights)
        
        # Permanently freeze this network
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
            
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, tokens, pad_mask=None):
        with torch.no_grad():
            x = self.embedding(tokens) * math.sqrt(self.embedding.embedding_dim)
            x = self.pos_encoder(x)
            x = self.dropout(x)
            
            out = self.planner(x, src_key_padding_mask=pad_mask)
            
            # Mean pooling over the sequence length
            if pad_mask is not None:
                mask = (~pad_mask).float().unsqueeze(-1)
                out = out * mask
                pooled = out.sum(dim=1) / mask.sum(dim=1)
            else:
                pooled = out.mean(dim=1)
                
            return pooled
