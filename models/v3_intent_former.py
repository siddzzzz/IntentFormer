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
        self.intent_slots = nn.Parameter(torch.randn(1, num_intents, d_model) * 0.02)
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        
        # Proposal 3: Temporal Positional Encoding for the Intent Slots
        # We give each slot a fixed sinusoidal embedding representing its temporal position
        # Target len is usually 128. With 4 slots, they represent tokens 0-31, 32-63, 64-95, 96-127
        # We anchor them at the center of their horizons: 16, 48, 80, 112
        pe = torch.zeros(512, d_model) # Max len 512
        position = torch.arange(0, 512, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('temporal_pe', pe)
        
    def forward(self, context_memory, context_pad_mask=None, target_len=128):
        batch_size = context_memory.size(0)
        intents = self.intent_slots.expand(batch_size, -1, -1)
        
        # 1. Cross attend to context to extract information
        attn_out, _ = self.cross_attn(query=intents, key=context_memory, value=context_memory, key_padding_mask=context_pad_mask)
        intents = self.ln1(intents + attn_out)
        
        # 2. Self attend to resolve dependencies between slots
        attn_out, _ = self.self_attn(query=intents, key=intents, value=intents)
        intents = self.ln2(intents + attn_out)
        
        # 3. Add Temporal Positional Encodings
        # Calculate the center points for each slot's horizon based on the target length
        horizon_size = target_len // self.num_intents
        horizon_centers = [(i * horizon_size) + (horizon_size // 2) for i in range(self.num_intents)]
        
        # Gather the specific PE vectors for these center positions
        # temporal_pe is [512, d_model]
        slot_pes = torch.stack([self.temporal_pe[pos] for pos in horizon_centers]) # [num_intents, d_model]
        slot_pes = slot_pes.unsqueeze(0).expand(batch_size, -1, -1) # [batch, num_intents, d_model]
        
        # Add the temporal tags to the intents so the decoder knows "when" they apply
        intents = intents + slot_pes
        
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

class IntentFormerV3(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_intents=4, 
                 planner_layers=2, decoder_layers=4, num_heads=8, 
                 d_ff=1024, max_len=512, dropout=0.1, tie_weights=True):
        super().__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        
        self.planner = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True),
            num_layers=planner_layers
        )
        
        self.intent_extraction = IntentExtraction(num_intents, d_model, num_heads)
        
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

    def forward(self, context_tokens, target_tokens, context_pad_mask=None, target_pad_mask=None, override_intents=None):
        device = context_tokens.device
        
        context_emb = self.embedding(context_tokens) * math.sqrt(self.d_model)
        context_emb = self.pos_encoder(context_emb)
        context_emb = self.dropout(context_emb)
        
        planner_out = self.planner(context_emb, src_key_padding_mask=context_pad_mask)
        
        if override_intents is not None:
            intents = override_intents
        else:
            # We pass the target length so the temporal PEs are calculated correctly
            target_len = target_tokens.size(1)
            intents = self.intent_extraction(planner_out, context_pad_mask, target_len=target_len)
            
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
        
        return logits, intents, all_cross_attn_weights
