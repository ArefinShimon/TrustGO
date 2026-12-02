"""ESM-2 mean-pooled embeddings (requires torch + fair-esm; run on a Colab GPU).

Sequences longer than the model context are split into windows of at most ``max_len`` residues;
the protein embedding is the length-weighted mean of the window embeddings.
"""
import numpy as np

ESM_MODELS = {  # fair-esm model name -> (final layer, embedding dim)
    'esm2_t6_8M_UR50D': (6, 320),
    'esm2_t12_35M_UR50D': (12, 480),
    'esm2_t30_150M_UR50D': (30, 640),
    'esm2_t33_650M_UR50D': (33, 1280),
}


def windows(seq, max_len=1022):
    """Split a sequence into consecutive windows of length <= max_len."""
    return [seq[i:i + max_len] for i in range(0, len(seq), max_len)] or ['']


def make_batches(items, toks_per_batch):
    """Group (key, seq) items (pre-sorted by length) so that batch_size * max_len <= toks_per_batch."""
    batches, cur, cur_max = [], [], 0
    for key, s in items:
        L = len(s) + 2
        if cur and max(cur_max, L) * (len(cur) + 1) > toks_per_batch:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append((key, s))
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return batches


def embed_sequences(ids, seqs, model_name='esm2_t12_35M_UR50D', toks_per_batch=4096,
                    max_len=1022, fp16=True, progress=True):
    """Return float32 array (len(ids), dim) of mean-pooled final-layer ESM-2 embeddings."""
    import torch
    import esm

    layer, dim = ESM_MODELS[model_name]
    model, alphabet = getattr(esm.pretrained, model_name)()
    conv = alphabet.get_batch_converter()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.eval().to(dev)
    if fp16 and dev == 'cuda':
        model = model.half()

    items = []  # (protein index, window index, window sequence)
    for pi, s in enumerate(seqs):
        for wi, w in enumerate(windows(s, max_len)):
            items.append(((pi, wi), w))
    items.sort(key=lambda x: len(x[1]))

    sums = np.zeros((len(seqs), dim), dtype=np.float64)
    lens = np.zeros(len(seqs), dtype=np.float64)
    batches = make_batches(items, toks_per_batch)
    it = batches
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(batches, desc=model_name)
        except ImportError:
            pass
    with torch.no_grad():
        for batch in it:
            data = [(str(k), s) for k, s in batch]
            _, _, toks = conv(data)
            out = model(toks.to(dev), repr_layers=[layer], return_contacts=False)
            rep = out['representations'][layer].float().cpu().numpy()
            for r, ((pi, _), s) in enumerate(batch):
                L = len(s)
                if L == 0:
                    continue
                sums[pi] += rep[r, 1:L + 1].mean(0) * L   # skip BOS token, weight window by length
                lens[pi] += L
    return (sums / np.maximum(lens, 1)[:, None]).astype(np.float32)
