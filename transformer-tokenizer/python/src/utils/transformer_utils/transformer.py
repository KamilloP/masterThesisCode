import torch as th
import torch.nn.functional as F
from typing import Optional, Callable
from tqdm import tqdm
import functools

from torch.nn.attention import sdpa_kernel, SDPBackend

class SwiGLUFeedForward(th.nn.Module):
    def __init__(self, hidden_dim: int, inner_dim: int, bias=False) -> None:
        """
        Args:
            hidden_dim: Dimension of input and output tensors.
            inner_dim: Dimension of the intermediate (inner) representation.
        """
        super().__init__()

        self.V = th.nn.Linear(hidden_dim, inner_dim, bias=bias)
        self.W1 = th.nn.Linear(hidden_dim, inner_dim, bias=bias)
        self.W2 = th.nn.Linear(inner_dim, hidden_dim, bias=bias)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, hidden_dim].

        Returns:
            Output tensor of shape [batch_size, seq_len, hidden_dim].
        """
        assert len(x.shape) == 3, f"Expected 3D tensor, got shape {x.shape}"

        h2 = F.silu(self.W1(x)) * self.V(x) # [batch_size, seq_len, inner_dim]
        result = self.W2(h2)

        return result

class RotaryPositionalEmbedding(th.nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        """
        Args:
            head_dim: Dimension of each attention head (must be even).
            max_seq_len: Maximum sequence length to precompute embeddings for.
            base: Base for computing rotation frequencies.

        """
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        inv_freq = (1.0 / base) ** (th.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("inv_freq", inv_freq) # NOT learnable, moves automatically to model.to(device)

        self._precompute_cache(max_seq_len)

    def _precompute_cache(self, seq_len: int) -> None:
        positions = th.arange(seq_len).float()
        freqs = th.outer(positions, self.inv_freq)   # [seq_len, head_dim // 2]
        emb   = th.cat((freqs, freqs), dim=-1)       # [seq_len, head_dim]
        self.register_buffer("cos_cached", th.cos(emb))
        self.register_buffer("sin_cached", th.sin(emb))
    
    
    def forward(self, x: th.Tensor, start_pos: int = 0) -> th.Tensor:
        _, _, seq_len, _ = x.shape
        idx = th.arange(start_pos, start_pos + seq_len) % self.cos_cached.size(0)
        cos = self.cos_cached[idx].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
        sin = self.sin_cached[idx].unsqueeze(0).unsqueeze(0)
    
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        x_rotated = th.cat((-x2, x1), dim=-1)        # rotate_half
    
        return x * cos + x_rotated * sin

def calculate_attention(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    key_weights: th.Tensor,
    rope: RotaryPositionalEmbedding,
    scale: float,
    device: th.device,
    mask: Optional[th.Tensor] = None,
    use_flash_attention: bool = False
) -> th.Tensor:
    """
    Args:
        q: Query tensor of shape [batch, num_heads, seq_len, head_dim].
        k: Key tensor of shape [batch, num_kv_heads, seq_len, head_dim].
        v: Value tensor of shape [batch, num_kv_heads, seq_len, head_dim].
        key_weights: Per-head key weights of shape [num_heads].
        rope: Rotary positional embedding module.
        scale: Scaling factor (typically 1/sqrt(head_dim)).
        device: Device to create the causal mask on.
        mask: Optional attention mask of shape [seq_len, seq_len]. If None, uses causal mask.
        use_flash_attention: if true, then uses F.scaled_dot_product_attention. 
            Attention: it forces ignoring key_weights right now!!!!!!
    Returns:
        Output tensor of shape [batch, num_heads, seq_len, head_dim].
    """
    batch, num_heads, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    q = rope(q)
    k = rope(k)
    if use_flash_attention:
        if not th.backends.cuda.flash_sdp_enabled():
            th.backends.cuda.enable_flash_sdp(True)
        return F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=mask is None,
            enable_gqa=True,
            scale=scale
        )

    key_weights = key_weights.to(device).view(1, num_heads, 1, 1)
    repeat_factor = num_heads // num_kv_heads
    k = k.repeat_interleave(repeat_factor, dim=1)
    k = k * key_weights

    attn_scores = th.einsum("bnsh, bnSh -> bnsS", q, k) * scale # [B, H, S, S]
    # attn_scores = th.matmul(q, k.transpose(-1, -2)) * scale

    if mask is None:
        causal = th.triu(
            th.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1
        )
        mask = causal.unsqueeze(0).unsqueeze(0)
    attn_scores = attn_scores + mask

    attn_weights = th.softmax(attn_scores, dim=-1)

    v = v.repeat_interleave(repeat_factor, dim=1)
    output = th.einsum("bnsS, bnSh -> bnsh", attn_weights, v)

    return output


class GroupedQueryAttention(th.nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        use_flash_attention: bool = False
    ) -> None:
        """
        Args:
            hidden_dim: Input/output dimension.
            num_heads: Number of query heads.
            head_dim: Dimension of each head.
            num_kv_heads: Number of key-value heads. If None, defaults to num_heads (standard MHA).
            use_flash_attention: whether to use or not flash attention. Currently ignore key_weights and uses
                F.scaled_dot_product_attention implementation.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.scale = head_dim ** -0.5

        assert num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_queries_per_kv = num_heads // self.num_kv_heads

        self.q_proj = th.nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = th.nn.Linear(hidden_dim, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = th.nn.Linear(hidden_dim, self.num_kv_heads * head_dim, bias=False)
        self.out_proj = th.nn.Linear(num_heads * head_dim, hidden_dim, bias=False)
        self.key_weights = th.nn.Parameter(th.ones(num_heads))
        self.rope = RotaryPositionalEmbedding(head_dim)
        self.use_flash_attention = use_flash_attention

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim].

        Returns:
            Output tensor of shape [batch, seq_len, hidden_dim].
        """
        assert len(x.shape) == 3
        batch, seq_len, _ = x.shape

        q = self.q_proj(x)  # [B, T, H*D]
        k = self.k_proj(x)  # [B, T, Kv*D]
        v = self.v_proj(x)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        output = calculate_attention(q=q, k=k, v=v, key_weights=self.key_weights,
            rope=self.rope, scale=self.scale, device=x.device, mask=None, use_flash_attention=self.use_flash_attention
        )

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, seq_len, self.num_heads * self.head_dim)
        output = self.out_proj(output)

        return output

def calculate_sliding_attention(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    key_weights: th.Tensor,
    rope: RotaryPositionalEmbedding,
    scale: float,
    device: th.device,
    window_size: int,
    use_flash_attention: bool = False
) -> th.Tensor:
    """
    Args:
        q: Query tensor of shape [batch, num_heads, seq_len, head_dim].
        k: Key tensor of shape [batch, num_kv_heads, seq_len, head_dim].
        v: Value tensor of shape [batch, num_kv_heads, seq_len, head_dim].
        key_weights: Per-head key weights of shape [num_heads].
        rope: Rotary positional embedding module.
        scale: Scaling factor (typically 1/sqrt(head_dim)).
        device: Device to create the causal mask on.
        window_size: Number of previous tokens each position can attend to.
        use_flash_attention: Same as in calculate_attention

    Returns:
        Output tensor of shape [batch, num_heads, seq_len, head_dim].
    """
    batch, num_heads, seq_len, head_dim = q.shape
    causal = th.triu(
        th.full((seq_len, seq_len), float("-inf"), device=device),
        diagonal=1
    )
    window_part = th.triu(
        th.full((seq_len, seq_len), float("-inf"), device=device),
        diagonal=window_size+1
    ).T
    mask = causal + window_part
    mask = mask.unsqueeze(0).unsqueeze(0)
    output = calculate_attention(q, k, v, key_weights, rope, scale, device, mask = mask, use_flash_attention=use_flash_attention)

    return output


class SWAttention(th.nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        window_size: int,
        num_kv_heads: Optional[int] = None, # Added, as sliding window also should allow GQA
        use_flash_attention: bool = False
    ) -> None:
        """
        Args:
            hidden_dim: Input/output dimension.
            num_heads: Number of attention heads.
            head_dim: Dimension of each head.
            window_size: Size of the sliding window.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.scale = head_dim ** -0.5

        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads # Added from GQA
        assert num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads" # Added from GQA
        self.q_proj = th.nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = th.nn.Linear(hidden_dim, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = th.nn.Linear(hidden_dim, self.num_kv_heads * head_dim, bias=False)
        self.out_proj = th.nn.Linear(num_heads * head_dim, hidden_dim, bias=False)
        self.key_weights = th.nn.Parameter(th.ones(num_heads))
        self.rope = RotaryPositionalEmbedding(head_dim)
        self.use_flash_attention = use_flash_attention

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim].

        Returns:
            Output tensor of shape [batch, seq_len, hidden_dim].
        """
        assert len(x.shape) == 3
        batch, seq_len, _ = x.shape

        q = self.q_proj(x)  # [B, T, H*D]
        k = self.k_proj(x)  # [B, T, Kv*D]
        v = self.v_proj(x)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        output = calculate_sliding_attention(q=q, k=k, v=v, key_weights=self.key_weights,
            rope=self.rope, scale=self.scale, device=x.device, window_size = self.window_size, 
            use_flash_attention=self.use_flash_attention
        )

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, seq_len, self.num_heads * self.head_dim)
        output = self.out_proj(output)
        return output


class Router(th.nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, top_k: int = 2) -> None:
        """
        Args:
            hidden_dim: Input dimension.
            num_experts: Total number of experts.
            top_k: Number of experts to activate per token.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.Wg = th.nn.Linear(hidden_dim, num_experts)

    def forward(self, x: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim].

        Returns:
            routing_weights: Tensor of shape [batch, seq_len, top_k] with softmax weights.
            expert_indices: Tensor of shape [batch, seq_len, top_k] with selected expert indices.
        """
        assert len(x.shape) == 3
        vals, expert_indices = th.topk(self.Wg(x), self.top_k)
        routing_weights = F.softmax(vals, dim=-1)

        return routing_weights, expert_indices


class MixtureOfExperts(th.nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        inner_dim: int,
        num_experts: int = 8,
        top_k: int = 2
    ) -> None:
        """
        Args:
            hidden_dim: Input/output dimension.
            inner_dim: Inner dimension of each expert.
            num_experts: Total number of experts.
            top_k: Number of experts to activate per token.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = th.nn.ModuleList([SwiGLUFeedForward(hidden_dim, inner_dim) for _ in range(num_experts)])
        self.router = Router(hidden_dim, num_experts, top_k=top_k)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim].

        Returns:
            Output tensor of shape [batch, seq_len, hidden_dim].
        """
        assert len(x.shape) == 3
        batch, seq_len, hidden_dim = x.shape

        results = []
        for e in self.experts:
            results.append(e(x))
        results = th.stack(results, dim=2)
        routing_weights, expert_indices = self.router(x) # each [batch, seq_len, top_k]
        idx = expert_indices.unsqueeze(-1).expand(-1, -1, -1, hidden_dim)
        selected = th.gather(results, dim=2, index=idx)
        output = selected * routing_weights.unsqueeze(-1)
        output = output.sum(dim=2)
        return output

class TransformerBlock(th.nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        ff_dim: int,
        num_heads: int,
        head_dim: int,
        use_sliding_window: bool = False,
        window_size: int = 128,
        use_moe: bool = False,
        num_experts: int = 8,
        top_k: int = 2,
        num_kv_heads: Optional[int] = None,
        use_flash_attention: bool = False
    ) -> None:
        """
        Args:
            hidden_dim: Hidden dimension.
            ff_dim: Feed-forward inner dimension.
            num_heads: Number of attention heads.
            head_dim: Dimension per attention head.
            use_sliding_window: Whether to use sliding window attention.
            window_size: Size of sliding window (if used).
            use_moe: Whether to use Mixture of Experts instead of single FFN.
            num_experts: Number of experts (if MoE).
            top_k: Number of experts per token (if MoE).
            num_kv_heads: Number of KV heads for GQA (None = standard MHA).
            use_flash_attention: Check calculate_attention.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ff_dim = ff_dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        if use_sliding_window:
            self.attention = SWAttention(hidden_dim, num_heads, head_dim, window_size, num_kv_heads=num_kv_heads, use_flash_attention=use_flash_attention)
        else:
            self.attention = GroupedQueryAttention(hidden_dim, num_heads, head_dim, num_kv_heads=num_kv_heads, use_flash_attention=use_flash_attention)
        self.rmsnorm1 = th.nn.RMSNorm((hidden_dim,))
        self.rmsnorm2 = th.nn.RMSNorm((hidden_dim,))
        if use_moe:
            self.ffn = MixtureOfExperts(hidden_dim, ff_dim, num_experts=num_experts, top_k=top_k)
        else:
            self.ffn = SwiGLUFeedForward(hidden_dim, ff_dim)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_dim].

        Returns:
            Output tensor of shape [batch, seq_len, hidden_dim].
        """
        result = x.clone()
        result = result + self.attention(self.rmsnorm1(result))
        result = result + self.ffn(self.rmsnorm2(result)) 

        assert x.shape == result.shape
        return result

class Transformer(th.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_layers: int,
        hidden_dim: int,
        ff_dim: int,
        num_heads: int,
        head_dim: int,
        use_sliding_window_alternating: bool = False,
        window_size: int = 128,
        use_moe: bool = False,
        num_experts: int = 8,
        top_k: int = 2,
        num_kv_heads: Optional[int] = None,
        use_flash_attention: bool = False,
        use_activation_checkpointing: bool = False
    ) -> None:
        """
        Args:
            vocab_size: Size of the vocabulary.
            n_layers: Number of transformer layers.
            hidden_dim: Hidden dimension.
            ff_dim: Feed-forward inner dimension.
            num_heads: Number of attention heads.
            head_dim: Dimension per attention head.
            use_sliding_window_alternating: Use sliding window on every other layer
            window_size: Size of sliding window.
            use_moe: Whether to use Mixture of Experts.
            num_experts: Number of experts (if MoE).
            top_k: Number of experts per token (if MoE).
            num_kv_heads: Number of KV heads for GQA.
            use_flash_attention: Check calculate_attention.
            use_activation_checkpointing: Self explanatory.
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.ff_dim = ff_dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.embedding = th.nn.Embedding(vocab_size, hidden_dim)
        self.layers =  th.nn.ModuleList([
            TransformerBlock(hidden_dim, ff_dim, num_heads, head_dim, 
                              use_sliding_window=(use_sliding_window_alternating and i%2==1),
                              window_size = window_size, 
                              use_moe = use_moe,
                              num_experts = num_experts,
                              top_k = top_k,
                              num_kv_heads=num_kv_heads, use_flash_attention=use_flash_attention) for i in range(n_layers)
        ])
        self.final_norm = th.nn.RMSNorm((hidden_dim,))
        # self.output_proj = th.nn.Linear(hidden_dim, vocab_size)
        self.actor = th.nn.ModuleList([SwiGLUFeedForward(hidden_dim, ff_dim), th.nn.RMSNorm((hidden_dim,)), th.nn.Linear(hidden_dim, vocab_size)])
        self.critic = th.nn.ModuleList([SwiGLUFeedForward(hidden_dim, ff_dim), th.nn.RMSNorm((hidden_dim,)), th.nn.Linear(hidden_dim, 1)])
        self.use_activation_checkpointing = use_activation_checkpointing

    def forward(self, x: th.Tensor, is_critic=False) -> th.Tensor:
        """
        Args:
            x: Token indices of shape [batch, seq_len].
            is_critic: if True, then critic. If false, then actor.
        Returns:
            Logits of shape: [batch, seq_len, vocab_size] if is_critic==False.
            Otherwise critic:[batch, seq_len, 1]
        """
        assert len(x.shape) == 2, f"Expected 2D input, got shape {x.shape}"

        x = self.embedding(x)
        for layer in self.layers:
            if self.use_activation_checkpointing:
                x = th.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = self.final_norm(x)
        # logits = self.output_proj(x)
        if is_critic:
            for layer in self.critic:
                x = layer(x)
        else:
            for layer in self.actor:
                x = layer(x)
        logits = x

        return logits

###############################################################################
# Training, eval #
###############################################################################

@th.no_grad
def eval_acc_step(model, x, y, device, weights=None):
    """
    Requires model.eval() and setting x, y to device before running.
    It takes argmax probability of model(x).
    x: (B, seq)
    y: (B, seq)
    """
    model_out = model(x)
    if weights is None:
        weights = th.ones_like(y, device=device)
    else:
        weights.to(device)
    acc = ((th.argmax(model_out, dim=-1) == y).to(th.float32).to(device) * weights).sum()
    num_examples = model_out.shape[0] * model_out.shape[1]
    return acc, num_examples

@th.no_grad
def eval_acc(model: th.nn.Module, dataloader: th.utils.data.DataLoader, DEVICE=th.device("cpu")):
    model.eval()
    sum_acc = 0
    num_examples = 0
    for x, y in dataloader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        acc, n_examples = eval_acc_step(model, x, y, DEVICE)
        
        sum_acc += acc
        num_examples += n_examples

    return sum_acc / num_examples


def eval_fn(step, model, dataloader, device):
    acc = eval_acc(model, dataloader, DEVICE=device)
    print(f"{step}: Avg eval accuracy {acc}")

def train_step(model, optimizer, x, y, weights=None, device=th.device("cpu")):
    """
    Requires model.train() and setting x, y to device before running.
    """
    optimizer.zero_grad()
    logits = model(x)
    # pred = th.argmax(model_out, dim=-1).th.float32
    B, S, V = logits.shape
    print("B,S,V=", B, S, V)
    loss = F.cross_entropy(
        logits.view(-1, V),
        y.view(-1),
        reduction="none"
    )
    if weights is None:
        weights = th.full_like(loss, 1/loss.numel(), device=device) # Almost as reduction=mean, but it does not use ignore_index...
    loss = (loss * weights).sum()
    loss.backward()
    optimizer.step()
    return loss

def train(
    model: th.nn.Module,
    optimizer: th.optim.Optimizer,
    dataloader: th.utils.data.DataLoader,
    eval_fn: functools.partial,
    num_epochs: int,
    device=th.device("cpu")
):
    model.train()

    for epoch in range(num_epochs):
        if epoch == 0:
            eval_fn(epoch, model)

        model.train()
        total_loss = 0.0
        num_batches = 0
        for i, (x, y) in tqdm(enumerate(dataloader)):
            x, y = x.to(device), y.to(device)
            train_step(model, optimizer, x, y, device=device)

        eval_fn(epoch, model)

@th.no_grad()
def token_choice_greedy(model_logits: th.Tensor) -> th.Tensor:
    """
    Select the most likely token (greedy decoding).

    Args:
        model_logits: Logits of shape [batch, seq_len, vocab_size].

    Returns:
        Selected token indices of shape [batch, 1].
    """
    assert len(model_logits.shape) == 3
    return th.argmax(model_logits[:, -1:, :], dim=-1)


@th.no_grad()
def generate(
    model: th.nn.Module,
    input: th.Tensor,
    gen_length: int,
    token_choice: Callable[[th.Tensor], th.Tensor] = token_choice_greedy,
    DEVICE=th.device("cpu")
) -> th.Tensor:
    """
    Generate new tokens autoregressively.

    Args:
        model: The transformer model.
        input: Initial token sequence of shape [batch, seq_len].
        gen_length: Number of tokens to generate.
        token_choice: Function to select next token from logits.

    Returns:
        Generated tokens of shape [batch, gen_length] (without the input).
    """
    assert len(input.shape) == 2
    model.eval()

    current_seq = input.to(DEVICE)
    output_tokens = []

    for _ in range(gen_length):
        output = model(current_seq)
        # print(output[0,0,0], output[0,0,1], output[0,0,2])
        new_tokens =  token_choice(output) # (B, 1)
        output_tokens.append(new_tokens)
        current_seq = th.cat([current_seq, new_tokens], dim=1)[:, 1:] # (B, S)

    return th.cat(output_tokens, dim=-1).to(DEVICE)

@th.no_grad()
def generate_until(model, seq, max_generated_size, end_token, device, token_choice=token_choice_greedy):
    seq = seq.clone()
    assert len(seq.shape) == 2
    assert seq.shape[0] == 1
    generated = []
    while (len(generated) == 0 or generated[-1] != end_token) and len(generated) < max_generated_size:
        tokens = generate(model, seq, 1, token_choice=token_choice, DEVICE=device) # shape: (1,1)
        seq = th.cat([seq, tokens], dim=1)
        generated.append(tokens[0,0].item())
    return generated

@th.no_grad()
def get_dist_after_with_temp_and_topp(
    model_logits: th.Tensor, top_p: float, t: float
) -> th.Tensor:
    """
    Apply temperature scaling and top-p (nucleus) sampling.

    Args:
        model_logits: Logits of shape [batch, seq_len, vocab_size].
        top_p: Cumulative probability threshold for nucleus sampling.
               0.0 = greedy (only most probable token)
               1.0 = full distribution
        t: Temperature for softmax. Higher = more uniform, lower = more peaked.

    Returns:
        Probability distribution of shape [batch, seq_len, vocab_size] with
        low-probability tokens zeroed out and remaining probabilities rescaled.
    """
    assert len(model_logits.shape) == 3

    logits = model_logits / t
    probs = th.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = th.sort(probs, descending=True, dim=-1)
    cum_probs = th.cumsum(sorted_probs, dim=-1)

    cutoff = cum_probs > top_p

    cutoff[..., 1:] = cutoff[..., :-1].clone()
    cutoff[..., 0] = False

    sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)

    sorted_probs = sorted_probs / (sorted_probs.sum(dim=-1, keepdim=True) + 1e-12)

    result = th.zeros_like(probs)
    result.scatter_(-1, sorted_idx, sorted_probs)

    return result


@th.no_grad()
def token_choice_adv(
    model_logits: th.Tensor, top_p: float, t: float
) -> th.Tensor:
    """
    Select next token using temperature and top-p sampling.

    Args:
        model_logits: Logits of shape [batch, seq_len, vocab_size].
        top_p: Nucleus sampling threshold.
        t: Temperature.

    Returns:
        Selected token indices of shape [batch, 1].
    """
    probs = get_dist_after_with_temp_and_topp(
        model_logits=model_logits[:, -1:, :], top_p=top_p, t=t
    )
    dist = th.distributions.Categorical(probs=probs)
    return dist.sample()

@th.no_grad()
def beam_search_generation(model, seq, max_generated_size, end_token, device, beam_width):
    assert max_generated_size > 0
    seq = seq.clone().to(device) # (B,S)
    assert len(seq.shape) == 2
    assert seq.shape[0] == 1
    generated = []
    model.eval()
    # Generating initial sequences
    nr_end_token = 0
    length = 1

    logprobs = F.log_softmax(model(seq)[0,-1,:], dim=-1).to(device) # (B, S, V) -> (V,)
    assert len(logprobs.shape) == 1
    logprobs, indices = th.topk(logprobs, beam_width)
    for i in range(beam_width):
        generated.append((th.tensor([indices[i].item()], device=device), logprobs[i]))
        if logprobs[i] == end_token:
            nr_end_token += 1
    
    while nr_end_token < beam_width and length < max_generated_size:
        length += 1
        nr_end_token = 0
        current_generated = []
        logperplexities = []
        for tokens, logperplexity in generated:
            if tokens[-1] == end_token:
                current_generated.append((tokens, logperplexity))
                logperplexities.append(logperplexity)
            else:
                logprobs = F.log_softmax(model(th.cat((seq, tokens.view(1, -1).to(device)), -1))[0,-1,:])
                logprobs, indices = th.topk(logprobs, beam_width)
                for i in range(beam_width):
                    curr_logperplexity = (logperplexity*(length-1) + logprobs[i])/length
                    current_generated.append((th.cat((tokens, th.tensor([indices[i]], device=device)), 0), curr_logperplexity))
                    logperplexities.append(curr_logperplexity)
        logperplexities = th.tensor(logperplexities).to(device)
        logperplexities, indices = th.topk(logperplexities, beam_width)
        generated = []
        for i in range(beam_width):
            generated.append(current_generated[indices[i]])
            tokens,_ = generated[-1]
            if tokens[-1] == end_token:
                nr_end_token += 1
    return [tokens.flatten() for tokens, logperplexity in generated]


@th.no_grad()
def topk_generation(
    model,
    seq,
    max_generated_size,
    end_token,
    device,
    nr_of_generated,
    k,
    temperature=1.,
):
    assert max_generated_size > 0
    assert seq.ndim == 2
    assert seq.shape[0] == 1

    seq = seq.clone().to(device).long()

    generated = []
    model.eval()

    for _ in range(nr_of_generated):
        current_generated = th.empty(
            (1, 0),
            dtype=th.long,
            device=device,
        )

        length = 0

        while length < max_generated_size:
            logits = model(
                th.cat((seq, current_generated), dim=-1)
            )[0, -1, :]

            probs = F.softmax(
                logits / temperature,
                dim=-1,
            ).to(device)

            probs, indices = th.topk(probs, k)

            idx = th.multinomial(probs, 1).item()
            next_token = indices[idx]

            current_generated = th.cat(
                (
                    current_generated,
                    next_token.view(1, 1),
                ),
                dim=1,
            ).to(device)

            length += 1

            if next_token.item() == end_token:
                break

        generated.append(current_generated.flatten())

    return generated

@th.no_grad()
def topp_generation(model, seq, max_generated_size, end_token, device, nr_of_generated, p, temperature=1.):
    assert max_generated_size > 0
    seq = seq.clone() # (B,S)
    assert len(seq.shape) == 2
    assert seq.shape[0] == 1
    generated = []
    model.eval()
    # Generating initial sequences

    for _ in range(nr_of_generated):
        current_generated = th.empty(
            (1, 0),
            dtype=th.long,
            device=device,
        )
        length = 0
        while length < max_generated_size:
            probs = F.softmax(
                model(th.cat((seq, current_generated.view(1, -1)), dim=-1))[0, -1, :]
                / temperature,
                dim=-1
            ).to(device)

            sorted_probs, sorted_indices = th.sort(probs, descending=True)
            cumulative_probs = th.cumsum(sorted_probs, dim=-1).to(device)

            k = th.searchsorted(cumulative_probs, p).item() + 1

            probs = sorted_probs[:k]
            indices = sorted_indices[:k]

            idx = th.multinomial(probs, 1).item()

            current_generated = th.cat(
                (
                    current_generated,
                    indices[idx].view(1, 1)
                ),
                dim=1
            )
            if current_generated[0, -1] == end_token:
                break
            length += 1 
        generated.append(current_generated.flatten())
    return generated
