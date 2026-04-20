import torch
import torch.nn as nn
import pickle
import re
import os
from collections import Counter

# ── Vocabulary Definition ──
PAD_TOKEN = '<pad>'
SOS_TOKEN = '<sos>'
EOS_TOKEN = '<eos>'
UNK_TOKEN = '<unk>'
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_IDX = 0

class Vocabulary:
    def __init__(self, name, min_freq=2):
        self.name = name
        self.min_freq = min_freq
        self.word2idx = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        self.idx2word = {i: t for t, i in self.word2idx.items()}
        self.freqs = Counter()

    def build(self, sentences):
        for tokens in sentences:
            self.freqs.update(tokens)
        for word, freq in sorted(self.freqs.items()):
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens, max_len):
        ids = [self.word2idx.get(t, self.word2idx[UNK_TOKEN]) for t in tokens[:max_len]]
        return [self.word2idx[SOS_TOKEN]] + ids + [self.word2idx[EOS_TOKEN]]

    def decode(self, ids):
        return [self.idx2word.get(i, UNK_TOKEN) for i in ids]

    def __len__(self):
        return len(self.word2idx)

# ── Model Components ──
class BahdanauAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        self.attn = nn.Linear(2 * enc_hid_dim + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        src_len = encoder_outputs.shape[0]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        enc_out = encoder_outputs.permute(1, 0, 2)
        energy = torch.tanh(self.attn(torch.cat([hidden, enc_out], dim=2)))
        attn_w = torch.softmax(self.v(energy).squeeze(2), dim=1)
        context = torch.bmm(attn_w.unsqueeze(1), enc_out).squeeze(1)
        return context, attn_w

class Encoder(nn.Module):
    def __init__(self, src_vocab_size, emb_dim, enc_hid_dim, dec_hid_dim, n_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(src_vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.rnn = nn.GRU(emb_dim, enc_hid_dim, num_layers=n_layers, bidirectional=True, dropout=dropout if n_layers > 1 else 0, batch_first=False)
        self.fc = nn.Linear(2 * enc_hid_dim, dec_hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.n_layers = n_layers

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        hidden_fwd, hidden_bwd = hidden[-2], hidden[-1]
        hidden_combined = torch.tanh(self.fc(torch.cat([hidden_fwd, hidden_bwd], dim=1)))
        return outputs, hidden_combined

class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, emb_dim, enc_hid_dim, dec_hid_dim, n_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.attention = BahdanauAttention(enc_hid_dim, dec_hid_dim)
        self.rnn = nn.GRU(emb_dim + 2 * enc_hid_dim, dec_hid_dim, num_layers=n_layers, dropout=dropout if n_layers > 1 else 0, batch_first=False)
        self.fc_out = nn.Linear(dec_hid_dim + 2 * enc_hid_dim + emb_dim, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.n_layers = n_layers

    def forward(self, tgt_token, hidden, encoder_outputs):
        tgt_token = tgt_token.unsqueeze(0)
        embedded = self.dropout(self.embedding(tgt_token))
        context, attn_w = self.attention(hidden, encoder_outputs)
        context_for_rnn = context.unsqueeze(0)
        rnn_input = torch.cat([embedded, context_for_rnn], dim=2)
        h = hidden.unsqueeze(0).repeat(self.n_layers, 1, 1)
        output, hidden_new = self.rnn(rnn_input, h)
        hidden_out = hidden_new[-1]
        prediction = self.fc_out(torch.cat([output.squeeze(0), context, embedded.squeeze(0)], dim=1))
        return prediction, hidden_out, attn_w

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, tgt_vocab, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tgt_vocab = tgt_vocab
        self.device = device
        self.sos_idx = tgt_vocab.word2idx[SOS_TOKEN]
        self.eos_idx = tgt_vocab.word2idx[EOS_TOKEN]

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        import random
        tgt_len, batch = tgt.shape
        tgt_vocab_size = len(self.tgt_vocab)
        outputs = torch.zeros(tgt_len, batch, tgt_vocab_size).to(self.device)
        enc_outputs, hidden = self.encoder(src)
        dec_input = tgt[0]
        for t in range(1, tgt_len):
            pred, hidden, _ = self.decoder(dec_input, hidden, enc_outputs)
            outputs[t] = pred
            teacher_force = random.random() < teacher_forcing_ratio
            dec_input = tgt[t] if teacher_force else pred.argmax(1)
        return outputs

# ── Cleaners ──
def clean_english(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s',.!?]", ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def tokenize_en(text: str):
    return text.split()

# ── Init & Load Logic ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_SRC_LEN = 20

def load_services():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'saved_models')

    import sys
    sys.modules['__main__'].Vocabulary = Vocabulary
    
    try:
        with open(os.path.join(models_dir, 'src_vocab.pkl'), 'rb') as f:
            src_vocab = pickle.load(f)
        with open(os.path.join(models_dir, 'tgt_vocab.pkl'), 'rb') as f:
            tgt_vocab = pickle.load(f)
    except FileNotFoundError:
        print("Missing vocab files in saved_models directory.")
        raise
        
    encoder = Encoder(len(src_vocab), 256, 512, 512, 2, 0.3)
    decoder = Decoder(len(tgt_vocab), 256, 512, 512, 2, 0.3)
    model = Seq2Seq(encoder, decoder, tgt_vocab, DEVICE).to(DEVICE)
    
    ckpt_path = os.path.join(models_dir, 'best_nmt_model.pt')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print("Model loaded successfully.")
    else:
        print("WARNING: best_nmt_model.pt not found, initializing empty weights (translation will be random!).")
        
    model.eval()
    return model, src_vocab, tgt_vocab

model, src_vocab, tgt_vocab = load_services()

@torch.no_grad()
def translate_sentence(sentence, max_len=50):
    tokens = tokenize_en(clean_english(sentence))
    src_ids = src_vocab.encode(tokens, MAX_SRC_LEN)
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(1).to(DEVICE)

    enc_outputs, hidden = model.encoder(src_tensor)
    dec_input = torch.tensor([tgt_vocab.word2idx[SOS_TOKEN]], dtype=torch.long).to(DEVICE)
    
    translated = []
    for _ in range(max_len):
        pred, hidden, _ = model.decoder(dec_input, hidden, enc_outputs)
        top1 = pred.argmax(1)
        if top1.item() == tgt_vocab.word2idx[EOS_TOKEN]:
            break
        translated.append(top1.item())
        dec_input = top1

    hi_tokens = tgt_vocab.decode(translated)
    return ' '.join(t for t in hi_tokens if t not in SPECIAL_TOKENS)
