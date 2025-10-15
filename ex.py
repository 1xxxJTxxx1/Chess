# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import chess


# 0. Настройки
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Используется устройство:", DEVICE)

# Ускорители на GPU (если доступны)
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# 1. FEN → Tensor (13 каналов)
# ============================================================
PIECE_TO_INDEX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11
}

def fen_to_tensor(fen: str) -> torch.Tensor:
    board = chess.Board(fen)
    tensor = np.zeros((13, 8, 8), dtype=np.float32)
    for rank in range(8):
        for file in range(8):
            piece = board.piece_at(chess.square(file, 7 - rank))
            if piece:
                tensor[PIECE_TO_INDEX[piece.symbol()], rank, file] = 1.0
    # 13-й канал — чей ход
    tensor[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    return torch.tensor(tensor, dtype=torch.float32)


# 2. Глобальное пространство ходов (фиксированный словарь UCI)
# ============================================================
FILES = "abcdefgh"
RANKS = "12345678"

def all_square_pairs():
    pairs = []
    for fr_file in FILES:
        for fr_rank in RANKS:
            for to_file in FILES:
                for to_rank in RANKS:
                    if fr_file == to_file and fr_rank == to_rank:
                        continue
                    pairs.append(f"{fr_file}{fr_rank}{to_file}{to_rank}")
    return pairs  # 64*64 - 64 = 4032

def all_promotion_uci():
    promos = []
    promo_pieces = ['q', 'r', 'b', 'n']
    # Белые: 7 -> 8
    for fi, f in enumerate(FILES):
        promos.extend([f"{f}7{f}8{p}" for p in promo_pieces])
        if fi - 1 >= 0:
            promos.extend([f"{f}7{FILES[fi-1]}8{p}" for p in promo_pieces])
        if fi + 1 < 8:
            promos.extend([f"{f}7{FILES[fi+1]}8{p}" for p in promo_pieces])
    # Чёрные: 2 -> 1
    for fi, f in enumerate(FILES):
        promos.extend([f"{f}2{f}1{p}" for p in promo_pieces])
        if fi - 1 >= 0:
            promos.extend([f"{f}2{FILES[fi-1]}1{p}" for p in promo_pieces])
        if fi + 1 < 8:
            promos.extend([f"{f}2{FILES[fi+1]}1{p}" for p in promo_pieces])
    return promos  # ~176

_global_pairs = all_square_pairs()
_global_promos = all_promotion_uci()
GLOBAL_UCI_MOVES = sorted(set(_global_pairs) | set(_global_promos))
N_GLOBAL = len(GLOBAL_UCI_MOVES)
UCI2IDX = {uci: i for i, uci in enumerate(GLOBAL_UCI_MOVES)}
print(f"Размер пространства ходов: {N_GLOBAL}")

def move_to_uci(m: chess.Move) -> str:
    return m.uci()


# 3. Загрузка датасета
# ============================================================
CSV_PATH = "fens_training_set.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Не найден файл: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, header=None, names=["fen", "move"], dtype=str)
df["move"] = df["move"].str.replace('"', '').str.strip()
df["fen"] = df["fen"].str.replace('"', '').str.strip()

def is_valid(fen, move_uci):
    try:
        b = chess.Board(fen)
        m = chess.Move.from_uci(move_uci)
        return m in b.legal_moves
    except Exception:
        return False

# Фильтрация невалидных
df = df[df.apply(lambda x: is_valid(x["fen"], x["move"]), axis=1)].reset_index(drop=True)
print("Валидных позиций:", len(df))


# 4. Dataset / DataLoader
# ============================================================
class ChessDataset(Dataset):
    def __init__(self, df, uci2idx, n_global):
        self.fens = df["fen"].tolist()
        self.moves = df["move"].tolist()
        self.uci2idx = uci2idx
        self.n_global = n_global
        # Кэшируем представление доски
        self.boards = [fen_to_tensor(f) for f in self.fens]

    def __len__(self):
        return len(self.fens)

    def __getitem__(self, idx):
        fen = self.fens[idx]
        x = self.boards[idx]              # [13,8,8] (float32)
        y_uci = self.moves[idx]

        b = chess.Board(fen)
        legal_uci = [m.uci() for m in b.legal_moves]

        # Булева маска легальности в глобальном пространстве
        mask = torch.zeros(self.n_global, dtype=torch.bool)
        for u in legal_uci:
            j = self.uci2idx.get(u)
            if j is not None:
                mask[j] = True

        y = self.uci2idx.get(y_uci, -1)   # таргет может быть -1 теоретически (редко)
        return x, torch.tensor(y, dtype=torch.long), mask

dataset = ChessDataset(df, UCI2IDX, N_GLOBAL)

val_size = int(0.1 * len(dataset))
train_size = len(dataset) - val_size
train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

pin = (DEVICE.type == "cuda")
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, pin_memory=pin)
val_loader   = DataLoader(val_ds,   batch_size=128, shuffle=False, pin_memory=pin)


# 5. Модель
# ============================================================
class ChessNet(nn.Module):
    def __init__(self, n_global=N_GLOBAL):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(13, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 1024), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(1024, n_global)
        )

    def forward(self, x, legal_mask: torch.Tensor | None = None):
        """
        x: [B, 13, 8, 8], float32/fp16
        legal_mask: [B, N_GLOBAL], dtype=bool (True=легально, False=нет)
        """
        x = self.cnn(x)
        logits = self.fc(x)  # [B, N_GLOBAL]
        if legal_mask is not None:

            illegal = ~legal_mask
            neg_inf = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(illegal, neg_inf)
        return logits


# 6. Обучение
# ============================================================
model = ChessNet(N_GLOBAL).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)


scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == "cuda"))

EPOCHS = 10
print("\nНачинаем обучение...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0

    for boards, targets, masks in train_loader:
        # фильтр редких -1 (на всякий)
        valid = (targets >= 0)
        if not valid.any():
            continue

        boards = boards[valid].to(DEVICE, non_blocking=pin)
        targets = targets[valid].to(DEVICE, non_blocking=pin)
        masks   = masks[valid].to(DEVICE, non_blocking=pin)  # bool

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == "cuda")):
            logits = model(boards, masks)   # [B, N_GLOBAL]
            loss = crit(logits, targets)

        scaler.scale(loss).backward()


        scaler.step(opt)
        scaler.update()

        total_loss += loss.item()

    scheduler.step()
    train_loss = total_loss / max(1, len(train_loader))
    print(f"[{epoch:02d}] TrainLoss={train_loss:.4f}")




# 7. Предсказание
# ============================================================
@torch.no_grad()
def predict_next_move(fen: str, top_k=5):
    model.eval()
    b = chess.Board(fen)
    legal = [m.uci() for m in b.legal_moves]
    if not legal:
        return []

    x = fen_to_tensor(fen).unsqueeze(0).to(DEVICE)
    mask = torch.zeros(1, N_GLOBAL, dtype=torch.bool, device=DEVICE)
    idxs = []
    for u in legal:
        j = UCI2IDX.get(u)
        if j is not None:
            mask[0, j] = True
            idxs.append(j)

    if not idxs:
        return []

    with torch.amp.autocast('cuda', enabled=(DEVICE.type == "cuda")):
        logits = model(x, mask)  # [1, N_GLOBAL]

    # Берём только легальные
    legal_idx = torch.tensor(idxs, dtype=torch.long, device=DEVICE)
    legal_logits = logits[0, legal_idx]
    probs = F.softmax(legal_logits, dim=0).float().cpu().numpy()

    order = np.argsort(-probs)[:top_k]
    return [(legal[i], float(probs[i])) for i in order]


# 8. Пример использования
# ============================================================
example_fen = "7k/5p1p/p2p1Pr1/1p4pQ/8/P1P5/2pr3P/2R2K2 w - - 0 1"
print("\nПример предсказания:")
for move, p in predict_next_move(example_fen, top_k=5):
    print(f"{move}: {p:.4f}")
