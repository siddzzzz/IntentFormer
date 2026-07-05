import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=256, n_heads=8, seq_len=256, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.seq_len = seq_len
        
        # Projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask (lower triangular)
        # Register as buffer so it moves with the model to devices
        self.register_buffer(
            "bias", 
            torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len)
        )
        
    def forward(self, x):
        B, N, d = x.shape
        
        # Compute Q, K, V
        q = self.q_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        k = self.k_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        v = self.v_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head) # (B, n_heads, N, N)
        
        # Apply causal mask
        scores = scores.masked_fill(self.bias[:, :, :N, :N] == 0, float('-inf'))
        
        # Softmax and attention weights
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        
        # Compute output
        out = torch.matmul(weights, v) # (B, n_heads, N, d_head)
        out = out.transpose(1, 2).contiguous().view(B, N, d) # (B, N, d)
        
        # Projection and residual dropout
        out = self.resid_dropout(self.out_proj(out))
        return out


class IntentGuidedSelfAttention(nn.Module):
    def __init__(self, d_model=256, n_heads=8, seq_len=256, prompt_len=128, decay_horizon=128, dropout=0.1, project_goal_once=False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.decay_horizon = decay_horizon
        self.project_goal_once = project_goal_once
        
        # Standard projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Goal projections (specialized subspace) - only instantiate if not projected once
        if not project_goal_once:
            self.k_goal_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_goal_proj = nn.Linear(d_model, d_model, bias=False)
            
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask (lower triangular)
        self.register_buffer(
            "bias", 
            torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len)
        )
        
        # Goal masking and decay factors
        # Goal is inactive for tokens < prompt_len, active for >= prompt_len
        goal_mask = torch.zeros(seq_len, 1)
        goal_mask[:self.prompt_len - 1, 0] = float('-inf') # Disable goal attention for prompt
        self.register_buffer("goal_mask", goal_mask.view(1, 1, seq_len, 1))
        
        # Decay scaling for goal attention scores
        gamma = torch.zeros(seq_len, 1)
        for i in range(seq_len):
            if i >= self.prompt_len - 1:
                t = i - (self.prompt_len - 1) + 1
                if self.decay_horizon is not None and self.decay_horizon > 0:
                    gamma[i, 0] = max(0.0, 1.0 - t / self.decay_horizon)
                else:
                    gamma[i, 0] = 1.0
            else:
                gamma[i, 0] = 0.0
        self.register_buffer("gamma", gamma.view(1, 1, seq_len, 1))
        
    def forward(self, x, goal=None, goal_k=None, goal_v=None):
        """
        Args:
            x: shape (B, N, d_model)
            goal: shape (B, d_model) or None
        """
        B, N, d = x.shape
        
        # Compute Q, K, V
        q = self.q_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        k = self.k_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        v = self.v_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2) # (B, n_heads, N, d_head)
        
        # Compute token attention scores
        s_tokens = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head) # (B, n_heads, N, N)
        s_tokens = s_tokens.masked_fill(self.bias[:, :, :N, :N] == 0, float('-inf'))
        
        # If goal is provided, inject it
        if goal is not None:
            if goal_k is not None and goal_v is not None:
                # Use pre-projected goal keys and values (shared/projected once)
                k_g = goal_k.view(B, self.n_heads, 1, self.d_head)
                v_g = goal_v.view(B, self.n_heads, 1, self.d_head)
            else:
                k_g = self.k_goal_proj(goal).view(B, self.n_heads, 1, self.d_head)
                v_g = self.v_goal_proj(goal).view(B, self.n_heads, 1, self.d_head)
            
            # Compute goal attention scores: dot product of query and goal key
            s_goal = torch.matmul(q, k_g.transpose(-2, -1)) / math.sqrt(self.d_head) # (B, n_heads, N, 1)
            
            # Apply decay scaling gamma
            s_goal = s_goal * self.gamma[:, :, :N, :]
            # Apply goal mask (disable goal for prompt indices)
            s_goal = s_goal + self.goal_mask[:, :, :N, :]
            
            # Concatenate token scores and goal scores
            # scores shape: (B, n_heads, N, N + 1)
            scores = torch.cat([s_tokens, s_goal], dim=-1)
            
            # Softmax
            weights = F.softmax(scores, dim=-1)
            weights = self.attn_dropout(weights)
            
            # Split weights into token weights and goal weights
            alpha_tokens = weights[..., :N] # (B, n_heads, N, N)
            alpha_goal = weights[..., N:]  # (B, n_heads, N, 1)
            
            # Cache for diagnostics
            self.last_alpha_goal = alpha_goal.detach()
            
            # Compute output
            out = torch.matmul(alpha_tokens, v) + alpha_goal * v_g # (B, n_heads, N, d_head)
        else:
            # Fallback to standard causal self-attention
            weights = F.softmax(s_tokens, dim=-1)
            weights = self.attn_dropout(weights)
            out = torch.matmul(weights, v)
            self.last_alpha_goal = None
            
        out = out.transpose(1, 2).contiguous().view(B, N, d) # (B, N, d)
        
        # Projection and residual dropout
        out = self.resid_dropout(self.out_proj(out))
        return out


class MLP(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, dropout=0.1):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_ff, bias=True)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(d_ff, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=8, seq_len=256, prompt_len=128, decay_horizon=128, dropout=0.1, use_intent=False, project_goal_once=False):
        super().__init__()
        self.use_intent = use_intent
        self.ln_1 = nn.LayerNorm(d_model)
        
        if use_intent:
            self.attn = IntentGuidedSelfAttention(
                d_model=d_model, n_heads=n_heads, seq_len=seq_len, 
                prompt_len=prompt_len, decay_horizon=decay_horizon, dropout=dropout,
                project_goal_once=project_goal_once
            )
        else:
            self.attn = CausalSelfAttention(
                d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=dropout
            )
            
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model=d_model, d_ff=d_model * 4, dropout=dropout)
        
    def forward(self, x, goal=None, goal_k=None, goal_v=None):
        if self.use_intent:
            x = x + self.attn(self.ln_1(x), goal=goal, goal_k=goal_k, goal_v=goal_v)
        else:
            x = x + self.attn(self.ln_1(x))
            
        x = x + self.mlp(self.ln_2(x))
        return x


class GoalPredictor(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
    def forward(self, x):
        return self.net(x)


class BaselineTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, seq_len=256, n_layers=6, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=dropout, use_intent=False)
            for _ in range(n_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying
        self.lm_head.weight = self.wte.weight
        
        # Apply custom initialization
        self.apply(self._init_weights)
        
        # Apply special scaled initialization to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('out_proj.weight') or pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))
                
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
            
    def forward(self, input_ids, attention_mask=None):
        B, N = input_ids.shape
        assert N <= self.seq_len, f"Cannot forward sequence of length {N}, maximum length is {self.seq_len}"
        
        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0) # (1, N)
        
        # Sum token and position embeddings
        x = self.wte(input_ids) + self.wpe(pos)
        x = self.drop(x)
        
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            
        x = self.ln_f(x)
        logits = self.lm_head(x) # (B, N, vocab_size)
        
        return logits, None


class IntentFormer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, seq_len=256, prompt_len=128, decay_horizon=128, n_layers=6, dropout=0.1, project_goal_once=False):
        super().__init__()
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.project_goal_once = project_goal_once
        
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        
        # Blocks with Intent-Guided Self Attention
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model, n_heads=n_heads, seq_len=seq_len, 
                prompt_len=prompt_len, decay_horizon=decay_horizon, 
                dropout=dropout, use_intent=True, project_goal_once=project_goal_once
            )
            for _ in range(n_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Goal predictor network
        self.goal_predictor = GoalPredictor(d_model=d_model, d_ff=d_model * 4, dropout=dropout)
        
        if project_goal_once:
            self.k_goal_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_goal_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Weight tying
        self.lm_head.weight = self.wte.weight
        
        # Apply custom initialization
        self.apply(self._init_weights)
        
        # Apply special scaled initialization to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('out_proj.weight') or pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))
                
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
            
    def forward_prompt_only(self, input_ids_prompt):
        """
        Runs only the prompt portion to extract the predicted goal.
        Args:
            input_ids_prompt: (B, N_p) where N_p is the prompt length
        Returns:
            predicted_goal: (B, d_model)
        """
        B, N_p = input_ids_prompt.shape
        device = input_ids_prompt.device
        
        pos = torch.arange(0, N_p, dtype=torch.long, device=device).unsqueeze(0)
        x = self.wte(input_ids_prompt) + self.wpe(pos)
        x = self.drop(x)
        
        # Forward prompt through block layers using goal=None (acts as standard causal self-attention)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, None, None, None, use_reentrant=False)
            else:
                x = block(x, goal=None, goal_k=None, goal_v=None)
            
        x = self.ln_f(x)
        
        # Mean-pool over all prompt tokens
        h_prompt_pool = x.mean(dim=1) # (B, d_model)
        
        # Predict goal vector
        predicted_goal = self.goal_predictor(h_prompt_pool)
        return predicted_goal
        
    def forward(self, input_ids, attention_mask=None, goal=None, prompt_len=None):
        """
        Runs the full sequence using the given goal vector for response tokens.
        If goal is not provided, this runs in training mode:
          1. Runs a baseline pass without goal conditioning to objectively extract
             target goal and prompt states (removing the feedback loop).
          2. Runs a second pass using the predicted goal vector.
        Args:
            input_ids: (B, N) where N is full sequence length
            goal: (B, d_model) or None
        """
        B, N = input_ids.shape
        device = input_ids.device
        
        # In training mode, goal is not provided beforehand. We perform the two-pass forward.
        if goal is None:
            # Pass 1: Baseline pass on full sequence (no goal nudge)
            # This allows extracting the natural completion target and prompt states
            logits_causal, x_causal = self.forward_with_goal(input_ids, goal=None)
            
            # Randomly sample a prompt length during training to make predictor robust to variable lengths
            if self.training:
                p_len = random.randint(4, self.prompt_len)
            else:
                p_len = prompt_len if prompt_len is not None else self.prompt_len
                
            # Mean-pool over prompt tokens
            h_prompt_pool = x_causal[:, :p_len, :].mean(dim=1) # (B, d_model)
            
            # Extract final layer state of the sequence's last token (detached target goal)
            target_goal = x_causal[:, -1, :].detach()
            
            # Predict the goal from the pooled prompt representation
            predicted_goal = self.goal_predictor(h_prompt_pool)
            
            # Pass 2: Goal-conditioned pass on full sequence using the predicted goal
            logits, _ = self.forward_with_goal(input_ids, goal=predicted_goal)
            
            return logits, {
                "predicted_goal": predicted_goal,
                "target_goal": target_goal,
                "logits_causal": logits_causal
            }
        else:
            # In inference mode, goal is pre-computed and provided
            logits, _ = self.forward_with_goal(input_ids, goal)
            return logits, None
            
    def forward_with_goal(self, input_ids, goal):
        """
        Forwards the input ids with a specific goal vector.
        Returns the output logits and the final layer hidden states (prior to lm_head).
        """
        B, N = input_ids.shape
        device = input_ids.device
        
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        x = self.drop(x)
        
        if goal is not None and self.project_goal_once:
            goal_k = self.k_goal_proj(goal)
            goal_v = self.v_goal_proj(goal)
        else:
            goal_k, goal_v = None, None
            
        # Forward through layers with goal conditioning active
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, goal, goal_k, goal_v, use_reentrant=False)
            else:
                x = block(x, goal=goal, goal_k=goal_k, goal_v=goal_v)
            
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits, x


if __name__ == "__main__":
    # Quick dimensions check
    B, N = 4, 256
    vocab_size = 10000
    prompt_len = 128
    
    x = torch.randint(0, vocab_size, (B, N))
    
    print("Testing Baseline Transformer...")
    baseline = BaselineTransformer(vocab_size=vocab_size, d_model=256, n_heads=8, seq_len=N, n_layers=4)
    logits, _ = baseline(x)
    print(f"  Logits shape: {logits.shape}")
    
    print("\nTesting IntentFormer...")
    model = IntentFormer(vocab_size=vocab_size, d_model=256, n_heads=8, seq_len=N, prompt_len=prompt_len, n_layers=4)
    logits, aux_outputs = model(x)
    print(f"  Logits shape: {logits.shape}")
    print(f"  Predicted goal shape: {aux_outputs['predicted_goal'].shape}")
    print(f"  Target goal shape: {aux_outputs['target_goal'].shape}")
