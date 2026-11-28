# ==========================================================================
# ЧАСТЬ 1 из 5. Автор: Хайретдинов Арсений (МТ-201)
# Загрузка данных, сводная таблица 150 WAV, проверка пар clean/noisy
# ==========================================================================

# %% 0. Импорты и настройки
import argparse
import json
import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="dataset", help="папка с clean/ и noisy/")
parser.add_argument("--out", default="output_lab3", help="папка для результатов")
args, _ = parser.parse_known_args()

DATA = Path(args.data)
OUT = Path(args.out)
FIG = OUT / "figures"
WAV_OUT = OUT / "processed_wav"
for p in (OUT, FIG, WAV_OUT):
    p.mkdir(parents=True, exist_ok=True)

if not (DATA / "clean").is_dir() or not (DATA / "noisy").is_dir():
    raise SystemExit(f"Не найдены {DATA}/clean и {DATA}/noisy. Сначала запустите download_dataset.py "
                     f"или укажите папку через --data.")

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


# %% 1. Чтение WAV
def wav_info(path):
    """Технические параметры из заголовка WAV (модуль wave из стандартной библиотеки)."""
    with wave.open(str(path), "rb") as w:
        return dict(sample_rate=w.getframerate(), channels=w.getnchannels(),
                    bit_depth=8 * w.getsampwidth(), n_samples=w.getnframes())


def read_norm(path):
    """Читает WAV и приводит отсчёты к диапазону [-1, 1] делением на полную шкалу (32768 для 16 бит).
    Нормировка одинаковая для всех файлов, поэтому отношения энергий (SNR) она не меняет."""
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x[:, 0]
    full = float(2 ** (8 * x.dtype.itemsize - 1))
    return sr, x.astype(np.float64) / full


def db(x, eps=1e-20):
    return 10 * np.log10(np.maximum(x, eps))


def snr_db(ref, test):
    """SNR по заданию: 10*log10( sum(ref^2) / sum((ref - test)^2) ), сигналы выровнены и одной длины."""
    assert len(ref) == len(test), "длины сигналов должны совпадать"
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - test) ** 2))


# %% 2. Сканирование датасета и сводная таблица 150 WAV
noise_types = sorted(p.name for p in (DATA / "noisy").iterdir() if p.is_dir())
NOISE = noise_types[0]
if len(noise_types) > 1:
    print(f"[!] В noisy/ несколько типов шума {noise_types}; берём {NOISE}")
snr_dirs = sorted((DATA / "noisy" / NOISE).iterdir(), key=lambda p: int(re.sub(r"\D", "", p.name)))
snr_dirs = [p for p in snr_dirs if p.is_dir()]
LEVELS = [int(re.sub(r"\D", "", p.name)) for p in snr_dirs]       # [0, 5, 10, 15]

CLEAN, NOISY = {}, {}
rows = []


def add_record(path, kind, phrase, snr_nominal):
    sr, x = read_norm(path)
    info = wav_info(path)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    rows.append(dict(
        kind=kind, phrase_id=phrase, noise_type=("-" if kind == "clean" else NOISE),
        nominal_snr_db=snr_nominal, file=str(path.relative_to(DATA)),
        sample_rate=sr, channels=info["channels"], bit_depth=info["bit_depth"],
        n_samples=len(x), duration_s=round(len(x) / sr, 4),
        min_value=float(x.min()), max_value=float(x.max()),
        peak_abs=peak, peak_dbfs=float(db(peak ** 2)), rms=rms, rms_dbfs=float(db(rms ** 2))))
    return x


for p in sorted((DATA / "clean").glob("*.wav")):
    CLEAN[p.stem] = add_record(p, "clean", p.stem, np.nan)
for d, lvl in zip(snr_dirs, LEVELS):
    for p in sorted(d.glob("*.wav")):
        phrase = p.stem.split("_")[0]
        NOISY[(phrase, lvl)] = add_record(p, "noisy", phrase, lvl)

summary = pd.DataFrame(rows)


clean_n = summary[summary.kind == "clean"].set_index("phrase_id")["n_samples"]
clean_sr = summary[summary.kind == "clean"].set_index("phrase_id")["sample_rate"]
noisy_mask = summary.kind == "noisy"
summary.loc[noisy_mask, "has_clean_pair"] = summary.loc[noisy_mask, "phrase_id"].isin(clean_n.index)
summary.loc[noisy_mask, "same_sr_as_clean"] = (summary.loc[noisy_mask, "sample_rate"]
                                               == summary.loc[noisy_mask, "phrase_id"].map(clean_sr))
summary.loc[noisy_mask, "same_length_as_clean"] = (summary.loc[noisy_mask, "n_samples"]
                                                   == summary.loc[noisy_mask, "phrase_id"].map(clean_n))
summary.to_csv(OUT / "all_files_summary.csv", index=False, encoding="utf-8-sig")

SR = int(summary["sample_rate"].iloc[0])
assert summary["sample_rate"].nunique() == 1, "частоты дискретизации в датасете различаются"

print("=== 1. Сводная таблица ===")
print(f"Тип шума: {NOISE}; уровни SNR: {LEVELS}")
print(f"Всего файлов: {len(summary)}  (clean: {(summary.kind == 'clean').sum()}, noisy: {noisy_mask.sum()})")
print(f"Частота дискретизации: {[int(v) for v in sorted(summary.sample_rate.unique())]} Гц; "
      f"каналов: {[int(v) for v in sorted(summary.channels.unique())]}; "
      f"разрядность: {[int(v) for v in sorted(summary.bit_depth.unique())]} бит")
print(f"Длительность, с: min {summary.duration_s.min():.2f}, max {summary.duration_s.max():.2f}, "
      f"средняя {summary.duration_s.mean():.2f}")
print(f"Пары clean/noisy: есть чистая пара — {int(summary.has_clean_pair.sum())}/{noisy_mask.sum()}, "
      f"совпадает частота — {int(summary.same_sr_as_clean.sum())}, совпадает длина — {int(summary.same_length_as_clean.sum())}")
assert summary.loc[noisy_mask, ["has_clean_pair", "same_sr_as_clean", "same_length_as_clean"]].all().all(), \
    "есть пары с разной длиной/частотой: их нужно выравнивать до расчёта метрик"
print("\nПервые строки таблицы:")
print(summary[["kind", "phrase_id", "nominal_snr_db", "duration_s", "peak_dbfs", "rms_dbfs"]].head(6).to_string(index=False))


# ==========================================================================
# ЧАСТЬ 2 из 5. Автор: Пуговкин Иван (МТ-201)
# Выбор трёх фраз; waveform, FFT и спектрограммы для чистой записи и 4 уровней SNR
# ==========================================================================

# %% 3. Выбор трёх фраз

dur = summary[summary.kind == "clean"].set_index("phrase_id")["duration_s"].sort_values()
PHRASES = [dur.index[0], dur.index[len(dur) // 2], dur.index[-1]]
PHRASE_LABEL = dict(zip(PHRASES, ["короткая", "средняя", "длинная"]))
print("\n=== 2. Выбранные фразы ===")
for ph in PHRASES:
    print(f"  {ph}: {dur[ph]:.2f} с ({PHRASE_LABEL[ph]})")
DESIGN = [p for p in sorted(CLEAN) if p not in PHRASES]


def versions(ph):
    """Чистая запись и четыре шумные версии одной фразы."""
    return [("чистая", CLEAN[ph])] + [(f"шум {s} дБ", NOISY[(ph, s)]) for s in LEVELS]


# %% 4. Графики: waveform / FFT / спектрограмма (одинаковые шкалы на всех панелях)
def plot_waveforms(ph):
    vs = versions(ph)
    lim = 1.05 * max(np.max(np.abs(x)) for _, x in vs)
    fig, axes = plt.subplots(len(vs), 1, figsize=(10, 8), sharex=True, sharey=True)
    for ax, (name, x) in zip(axes, vs):
        ax.plot(np.arange(len(x)) / SR, x, lw=0.5)
        ax.set_ylim(-lim, lim)
        ax.set_title(name, loc="left", fontsize=8, pad=2)
    axes[-1].set_xlabel("время, с")
    fig.supylabel("амплитуда, отн. полной шкалы")
    fig.suptitle(f"Waveform, фраза {ph} (одинаковые шкалы амплитуды)")
    fig.tight_layout()
    fig.savefig(FIG / f"{ph}_waveform.png", dpi=130)
    plt.close(fig)


def spectrum_db(x):
    """Амплитудный спектр (БПФ с окном Ханна) в дБ относительно полной шкалы."""
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    mag = np.abs(X) / (w.sum() / 2)
    return np.fft.rfftfreq(len(x), 1 / SR), 20 * np.log10(mag + 1e-12)


def plot_fft(ph):
    vs = versions(ph)
    spectra = [spectrum_db(x) for _, x in vs]
    top = max(s.max() for _, s in spectra)
    fig, axes = plt.subplots(len(vs), 1, figsize=(10, 8), sharex=True, sharey=True)
    for ax, (name, _), (f, s) in zip(axes, vs, spectra):
        ax.plot(f, s, lw=0.6)
        ax.set_ylim(top - 90, top + 3)
        ax.set_title(name, loc="left", fontsize=8, pad=2)
    axes[-1].set_xlabel("частота, Гц")
    fig.supylabel("амплитуда спектра, дБ отн. полной шкалы")
    axes[-1].set_xlim(0, SR / 2)
    fig.suptitle(f"Амплитудный спектр (FFT), фраза {ph} (одинаковые шкалы)")
    fig.tight_layout()
    fig.savefig(FIG / f"{ph}_fft.png", dpi=130)
    plt.close(fig)


def spec_db(x):
    f, t, S = signal.spectrogram(x, SR, window="hann", nperseg=256, noverlap=224, scaling="density")
    return f, t, db(S, 1e-14)


def plot_spectrograms(ph):
    vs = versions(ph)
    specs = [spec_db(x) for _, x in vs]
    vmax = max(S.max() for _, _, S in specs)
    vmin = vmax - 80
    fig, axes = plt.subplots(len(vs), 1, figsize=(10, 10), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, _), (f, t, S) in zip(axes, vs, specs):
        im = ax.pcolormesh(t, f, S, vmin=vmin, vmax=vmax, shading="auto", cmap="magma", rasterized=True)
        ax.set_title(name, loc="left", fontsize=8, pad=2)
        ax.grid(False)
    axes[-1].set_xlabel("время, с")
    fig.supylabel("частота, Гц")
    fig.suptitle(f"Спектрограммы, фраза {ph} (окно 32 мс, шаг 4 мс, шкала {vmin:.0f}...{vmax:.0f} дБ)")
    fig.colorbar(im, ax=axes, label="плотность мощности, дБ")
    fig.savefig(FIG / f"{ph}_spectrogram.png", dpi=130)
    plt.close(fig)


for ph in PHRASES:
    plot_waveforms(ph)
    plot_fft(ph)
    plot_spectrograms(ph)
print(f"Сохранено графиков waveform/FFT/спектрограмм: {3 * len(PHRASES)} (папка {FIG})")


# ==========================================================================
# ЧАСТЬ 3 из 5. Автор: Солдатенков Владимир (МТ-203)
# Анализ шума: noise = noisy - clean, SNR для 120 записей, спектры, полосы
# ==========================================================================

# %% 5. Измерения шума по всем 120 записям
def welch_psd(x, nperseg=512):
    return signal.welch(x, SR, window="hann", nperseg=nperseg, noverlap=nperseg // 2)


BANDS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, SR / 2 + 1)]
BAND_NAMES = ["0-250", "250-500", "500-1000", "1000-2000", "2000-4000"]


def band_shares(f, p):
    return [100 * p[(f >= a) & (f < b)].sum() / p.sum() for a, b in BANDS]


noise_rows = []
PSD_NOISE = {lvl: [] for lvl in LEVELS}
PSD_SPEECH = []
for ph in sorted(CLEAN):
    c = CLEAN[ph]
    PSD_SPEECH.append(welch_psd(c)[1])
    for lvl in LEVELS:
        y = NOISY[(ph, lvl)]
        n = y - c
        f, pn = welch_psd(n)
        PSD_NOISE[lvl].append(pn)
        cs = np.cumsum(pn) / pn.sum()
        noise_rows.append(dict(
            phrase_id=ph, nominal_snr_db=lvl, measured_snr_db=snr_db(c, y),
            noise_rms_dbfs=db(np.mean(n ** 2)), noisy_rms_dbfs=db(np.mean(y ** 2)),
            corr_clean_noise=float(np.corrcoef(c, n)[0, 1]),
            f_peak_hz=float(f[np.argmax(pn)]), f50_hz=float(f[np.searchsorted(cs, 0.5)]),
            f90_hz=float(f[np.searchsorted(cs, 0.9)]),
            centroid_hz=float(np.sum(f * pn) / pn.sum()),
            **{f"share_{nm}_pct": v for nm, v in zip(BAND_NAMES, band_shares(f, pn))}))
noise_df = pd.DataFrame(noise_rows)
noise_df["offset_db"] = noise_df["measured_snr_db"] - noise_df["nominal_snr_db"]
noise_df.to_csv(OUT / "noise_analysis_120.csv", index=False, encoding="utf-8-sig")

by_level = noise_df.groupby("nominal_snr_db").agg(
    measured_snr_mean=("measured_snr_db", "mean"), measured_snr_min=("measured_snr_db", "min"),
    measured_snr_max=("measured_snr_db", "max"), offset_mean=("offset_db", "mean"),
    noise_rms_dbfs=("noise_rms_dbfs", "mean"), noisy_rms_dbfs=("noisy_rms_dbfs", "mean"),
    f_peak_hz=("f_peak_hz", "median"), f50_hz=("f50_hz", "median"), f90_hz=("f90_hz", "median"),
    corr_clean_noise=("corr_clean_noise", "mean")).round(2)
by_level.to_csv(OUT / "noise_analysis_by_level.csv", encoding="utf-8-sig")

psd_speech = np.mean(PSD_SPEECH, axis=0)
psd_noise = {lvl: np.mean(v, axis=0) for lvl, v in PSD_NOISE.items()}
f_psd = f
cs_speech = np.cumsum(psd_speech) / psd_speech.sum()

print("\n=== 3. Анализ шума (по всем 120 записям) ===")
print(by_level.to_string())
steps = np.diff(by_level["noise_rms_dbfs"].values)
print(f"Изменение уровня шума между соседними папками, дБ: {np.round(steps, 2).tolist()}")
print(f"Спектр речи: f50 = {f_psd[np.searchsorted(cs_speech, 0.5)]:.0f} Гц, f90 = {f_psd[np.searchsorted(cs_speech, 0.9)]:.0f} Гц")
shape = {lvl: psd_noise[lvl] / psd_noise[lvl].sum() for lvl in LEVELS}
corr_shape = np.corrcoef([shape[l] for l in LEVELS])
print(f"Корреляция нормированных спектров шума между уровнями: min {corr_shape.min():.3f} (форма спектра не меняется)")
print("Доли энергии по полосам, %: шум (среднее по уровням) | речь")
sh_noise = np.mean([band_shares(f_psd, psd_noise[l]) for l in LEVELS], axis=0)
sh_speech = band_shares(f_psd, psd_speech)
for nm, a, b in zip(BAND_NAMES, sh_noise, sh_speech):
    print(f"  {nm:>9} Гц: {a:5.1f} | {b:5.1f}")
print("Где шум сильнее речи (локальный SNR < 0 дБ), по полосам 250 Гц:")
edges = np.arange(0, SR / 2 + 1, 250)
for lvl in LEVELS:
    dom = [f"{int(a)}-{int(b)}" for a, b in zip(edges[:-1], edges[1:])
           if psd_noise[lvl][(f_psd >= a) & (f_psd < b)].sum() > psd_speech[(f_psd >= a) & (f_psd < b)].sum()]
    print(f"  {lvl:>2} дБ: {', '.join(dom) if dom else 'нигде'}")

# %% 6. Графики анализа шума
fig, ax = plt.subplots(figsize=(9, 4.5))
for lvl in LEVELS:
    ax.plot(f_psd, db(psd_noise[lvl]), label=f"шум, папка {lvl} дБ")
ax.plot(f_psd, db(psd_speech), "k", lw=2, label="речь (чистые)")
ax.set(xlabel="частота, Гц", ylabel="PSD, дБ/Гц", title="Средние спектры мощности: речь и шум по уровням SNR")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "noise_psd_by_level.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(BAND_NAMES))
ax.bar(x - 0.2, sh_noise, 0.4, label="шум", color="#d9534f")
ax.bar(x + 0.2, sh_speech, 0.4, label="речь", color="#4c78a8")
ax.set_xticks(x)
ax.set_xticklabels(BAND_NAMES)
ax.set(xlabel="полоса, Гц", ylabel="доля энергии, %", title="Распределение энергии по частотным полосам")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "noise_vs_speech_bands.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
for lvl in LEVELS:
    ax.plot(f_psd, db(psd_speech) - db(psd_noise[lvl]), label=f"{lvl} дБ")
ax.axhline(0, color="k", lw=1)
ax.set(xlabel="частота, Гц", ylabel="локальный SNR, дБ", title="Локальное отношение речь/шум по частотам (ниже 0 — шум сильнее речи)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "local_snr_by_frequency.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([noise_df[noise_df.nominal_snr_db == l]["measured_snr_db"] for l in LEVELS])
ax.set_xticklabels([str(l) for l in LEVELS])
ax.plot(range(1, len(LEVELS) + 1), LEVELS, "r--o", label="номинал по названию папки")
ax.set(xlabel="номинальный SNR, дБ", ylabel="измеренный SNR, дБ", title="Измеренный SNR по 120 записям")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "measured_vs_nominal_snr.png", dpi=130)
plt.close(fig)


# ==========================================================================
# ЧАСТЬ 4 из 5. Автор: Старостенко Максим (МТ-201)
# Выбор и применение одного частотного фильтра, сохранение 12 WAV
# ==========================================================================

# %% 7. Проектирование фильтра: режекторный (bandstop) на пике спектра шума

shapes = []
for ph in DESIGN:
    for lvl in LEVELS:
        n = NOISY[(ph, lvl)] - CLEAN[ph]
        p = welch_psd(n)[1]
        shapes.append(p / p.sum())
shape_mean = np.mean(shapes, axis=0)
smooth = np.convolve(shape_mean, np.ones(5) / 5, mode="same")
search = (f_psd >= 200) & (f_psd <= 3500)
i_peak = np.where(search)[0][np.argmax(smooth[search])]
i_lo = i_peak
while i_lo > 0 and smooth[i_lo - 1] >= 0.5 * smooth[i_peak]:
    i_lo -= 1
i_hi = i_peak
while i_hi < len(smooth) - 1 and smooth[i_hi + 1] >= 0.5 * smooth[i_peak]:
    i_hi += 1
F_LOW = int(round(f_psd[i_lo] / 10) * 10)
F_HIGH = int(round(f_psd[i_hi] / 10) * 10)
F_PEAK = float(f_psd[i_peak])
ORDER = 4
SOS = signal.butter(ORDER, [F_LOW, F_HIGH], btype="bandstop", fs=SR, output="sos")
FILTER_DESC = f"Баттерворт, режекторный, порядок {ORDER}, {F_LOW}-{F_HIGH} Гц, sosfiltfilt (нулевая фаза)"


def apply_filter(x, sos=SOS):

    return signal.sosfiltfilt(sos, x)


print("\n=== 4. Фильтр ===")
print(f"Пик спектра шума: {F_PEAK:.0f} Гц; полоса по уровню -3 дБ: {F_LOW}-{F_HIGH} Гц")
print(f"Фильтр: {FILTER_DESC}")

# %% 8. Эксперимент на проектной выборке (27 фраз × 4 уровня = 108 записей): как зависит ΔSNR от ширины полосы
center = (F_LOW + F_HIGH) / 2
half_widths = [25, 50, 100, 150, 200, 250, 300, 400]
sweep = {lvl: [] for lvl in LEVELS}
for hw in half_widths:
    sos_hw = signal.butter(ORDER, [center - hw, center + hw], btype="bandstop", fs=SR, output="sos")
    for lvl in LEVELS:
        d = [snr_db(CLEAN[ph], apply_filter(NOISY[(ph, lvl)], sos_hw)) - snr_db(CLEAN[ph], NOISY[(ph, lvl)])
             for ph in DESIGN]
        sweep[lvl].append(np.mean(d))
sweep_df = pd.DataFrame(sweep, index=[f"±{hw}" for hw in half_widths]).round(2)
sweep_df.index.name = "полуширина полосы подавления, Гц"
sweep_df.to_csv(OUT / "design_sweep_bandwidth.csv", encoding="utf-8-sig")
print(f"\nПроектная выборка (108 записей): средний ΔSNR, дБ, для центра {center:.0f} Гц")
print(sweep_df.to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
for lvl in LEVELS:
    ax.plot(half_widths, sweep[lvl], "o-", label=f"{lvl} дБ")
ax.axhline(0, color="k", lw=1)
ax.axvline((F_HIGH - F_LOW) / 2, color="gray", ls="--", label="выбранная полуширина")
ax.set(xlabel="полуширина полосы подавления, Гц", ylabel="средний ΔSNR, дБ",
       title="Проектная выборка (27 фраз): ширина полосы режекции и ΔSNR")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "design_sweep_bandwidth.png", dpi=130)
plt.close(fig)


design_in, design_d = [], []
for ph in DESIGN:
    for lvl in LEVELS:
        before = snr_db(CLEAN[ph], NOISY[(ph, lvl)])
        design_in.append(before)
        design_d.append(snr_db(CLEAN[ph], apply_filter(NOISY[(ph, lvl)])) - before)
slope, intercept = np.polyfit(design_in, design_d, 1)
BREAK_EVEN = -intercept / slope
print(f"\nЛинейная аппроксимация ΔSNR(SNR_вх) на 108 записях: ΔSNR ≈ {slope:.2f}·SNR + {intercept:.2f}; "
      f"ΔSNR = 0 при входном SNR ≈ {BREAK_EVEN:.1f} дБ")

# График АЧХ фильтра
w, h = signal.sosfreqz(SOS, worN=4096, fs=SR)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(w, 20 * np.log10(np.abs(h) + 1e-12), label="один проход")
ax.plot(w, 40 * np.log10(np.abs(h) + 1e-12), label="sosfiltfilt (вперёд и назад)")
ax.axvspan(F_LOW, F_HIGH, color="red", alpha=0.1, label="полоса по -3 дБ спектра шума")
ax.set(ylim=(-60, 3), xlabel="частота, Гц", ylabel="усиление, дБ", title="АЧХ режекторного фильтра")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "filter_response.png", dpi=130)
plt.close(fig)

# %% 9. Применение к 12 тестовым записям (3 фразы × 4 уровня) и сохранение WAV
FILT = {}
SAVED = {}
CLIPPED = {}
for ph in PHRASES:
    for lvl in LEVELS:
        y = apply_filter(NOISY[(ph, lvl)])
        y_int = np.round(y * 32768)
        CLIPPED[(ph, lvl)] = int(np.sum((y_int > 32767) | (y_int < -32768)))
        y16 = np.clip(y_int, -32768, 32767).astype(np.int16)
        path = WAV_OUT / f"{ph}_{NOISE}_sn{lvl}_bandstop.wav"
        wavfile.write(path, SR, y16)
        sr_chk, y_chk = read_norm(path)
        assert sr_chk == SR and len(y_chk) == len(CLEAN[ph]), "обработанный файл не совпал по параметрам"
        FILT[(ph, lvl)] = y_chk
        SAVED[(ph, lvl)] = path
print(f"\nСохранено обработанных WAV: {len(SAVED)} (папка {WAV_OUT}), оригиналы не изменены")


# ==========================================================================
# ЧАСТЬ 5 из 5. Автор: Барышников Георгий (МТ-201)
# SNR до/после, ΔSNR, клиппинг, таблица экспериментов (24 строки), сравнение спектров
# ==========================================================================

# %% 10. Таблица экспериментов
exp_rows = []
eid = 0
for ph in PHRASES:
    c = CLEAN[ph]
    for lvl in LEVELS:
        eid += 1
        y, z = NOISY[(ph, lvl)], FILT[(ph, lvl)]
        n = y - c
        snr_b, snr_a = snr_db(c, y), snr_db(c, z)
        d = snr_a - snr_b

        noise_removed = 100 * (1 - np.sum(apply_filter(n) ** 2) / np.sum(n ** 2))
        speech_removed = 100 * np.sum((c - apply_filter(c)) ** 2) / np.sum(c ** 2)
        verdict = "помог" if d > 0.5 else ("ухудшил" if d < -0.5 else "почти без изменений")
        comment = (f"{verdict}: удалено {noise_removed:.0f}% энергии шума и искажено "
                   f"{speech_removed:.0f}% энергии речи")
        peak_b, peak_a = np.max(np.abs(y)), np.max(np.abs(z))
        base = dict(experiment_id=f"E{eid:02d}", phrase_id=ph, nominal_snr_db=lvl)
        exp_rows.append({**base, "stage": "до", "file": f"noisy/{NOISE}/{lvl}dB/{ph}_{NOISE}_sn{lvl}.wav",
                         "filter": "-", "snr_db": snr_b, "delta_snr_db": np.nan,
                         "rms_dbfs": db(np.mean(y ** 2)), "peak_dbfs": db(peak_b ** 2), "clipped_samples": 0,
                         "noise_energy_removed_pct": np.nan, "speech_energy_distorted_pct": np.nan,
                         "comment": "исходная зашумлённая запись"})
        exp_rows.append({**base, "stage": "после", "file": str(SAVED[(ph, lvl)].relative_to(OUT)),
                         "filter": FILTER_DESC, "snr_db": snr_a, "delta_snr_db": d,
                         "rms_dbfs": db(np.mean(z ** 2)), "peak_dbfs": db(peak_a ** 2),
                         "clipped_samples": CLIPPED[(ph, lvl)],
                         "noise_energy_removed_pct": noise_removed, "speech_energy_distorted_pct": speech_removed,
                         "comment": comment})
exp = pd.DataFrame(exp_rows)
num_cols = ["snr_db", "delta_snr_db", "rms_dbfs", "peak_dbfs", "noise_energy_removed_pct", "speech_energy_distorted_pct"]
exp[num_cols] = exp[num_cols].round(3)
exp.to_csv(OUT / "experiments_table.csv", index=False, encoding="utf-8-sig")

after = exp[exp.stage == "после"]
print("\n=== 5. SNR до и после фильтрации (12 записей) ===")
tbl = exp.pivot_table(index=["phrase_id", "nominal_snr_db"], columns="stage", values="snr_db").reindex(columns=["до", "после"])
tbl["ΔSNR"] = tbl["после"] - tbl["до"]
print(tbl.round(2).to_string())
print(f"\nСтрок в таблице экспериментов: {len(exp)} (ожидается 24)")
print(f"Клиппинг после фильтрации: {int(after.clipped_samples.sum())} отсчётов во всех 12 файлах; "
      f"максимальный пик {after.peak_dbfs.max():.2f} дБFS")
print("Средний ΔSNR по уровням (12 записей):")
print(after.groupby("nominal_snr_db")["delta_snr_db"].mean().round(2).to_string())
print(f"Помогло: {(after.delta_snr_db > 0.5).sum()}, почти без изменений: {(after.delta_snr_db.abs() <= 0.5).sum()}, "
      f"ухудшило: {(after.delta_snr_db < -0.5).sum()}")
assert len(exp) >= 24

# %% 11. Сравнение спектров и итоговые графики
mid = PHRASES[1]
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, lvl in zip(axes.ravel(), LEVELS):
    for name, x, kw in [("чистая", CLEAN[mid], dict(color="k", lw=1.5)),
                        ("зашумлённая", NOISY[(mid, lvl)], dict(color="#d9534f", lw=1)),
                        ("после фильтра", FILT[(mid, lvl)], dict(color="#2e8b57", lw=1))]:
        f_, p_ = welch_psd(x)
        ax.plot(f_, db(p_), label=name, **kw)
    ax.axvspan(F_LOW, F_HIGH, color="gray", alpha=0.15)
    ax.set_title(f"{mid}, папка {lvl} дБ")
    ax.set_xlabel("частота, Гц")
    ax.set_ylabel("PSD, дБ/Гц")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(FIG / f"{mid}_psd_before_after.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True, constrained_layout=True)
all_specs = {}
for r, lvl in enumerate([LEVELS[0], LEVELS[-1]]):
    for k, (name, x) in enumerate([("чистая", CLEAN[mid]), (f"шум {lvl} дБ", NOISY[(mid, lvl)]),
                                   (f"после фильтра ({lvl} дБ)", FILT[(mid, lvl)])]):
        all_specs[(r, k)] = (name, *spec_db(x))
vmax = max(v[3].max() for v in all_specs.values())
for (r, k), (name, f_, t_, S) in all_specs.items():
    im = axes[r, k].pcolormesh(t_, f_, S, vmin=vmax - 80, vmax=vmax, shading="auto", cmap="magma", rasterized=True)
    axes[r, k].set_title(name)
    axes[r, k].grid(False)
    if r == 1:
        axes[r, k].set_xlabel("время, с")
    if k == 0:
        axes[r, k].set_ylabel("частота, Гц")
fig.colorbar(im, ax=axes, label="плотность мощности, дБ")
fig.suptitle(f"Спектрограммы до и после фильтрации, фраза {mid} (общая шкала)")
fig.savefig(FIG / f"{mid}_spectrograms_before_after.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.25
for i, ph in enumerate(PHRASES):
    vals = [after[(after.phrase_id == ph) & (after.nominal_snr_db == l)]["delta_snr_db"].iloc[0] for l in LEVELS]
    ax.bar(np.arange(len(LEVELS)) + (i - 1) * width, vals, width, label=f"{ph} ({PHRASE_LABEL[ph]})")
ax.axhline(0, color="k", lw=1)
ax.set_xticks(range(len(LEVELS)))
ax.set_xticklabels([f"{l} дБ" for l in LEVELS])
ax.set(xlabel="номинальный SNR", ylabel="ΔSNR, дБ", title="Изменение SNR после режекторного фильтра (12 записей)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "delta_snr_12_records.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(design_in, design_d, s=14, alpha=0.5, label="проектная выборка (108)")
test_in = [snr_db(CLEAN[ph], NOISY[(ph, l)]) for ph in PHRASES for l in LEVELS]
test_d = [snr_db(CLEAN[ph], FILT[(ph, l)]) - snr_db(CLEAN[ph], NOISY[(ph, l)]) for ph in PHRASES for l in LEVELS]
ax.scatter(test_in, test_d, s=40, c="red", marker="s", label="тестовые 12 записей")
xs = np.linspace(min(design_in), max(design_in), 50)
ax.plot(xs, slope * xs + intercept, "k--", lw=1, label=f"ΔSNR=0 при SNR≈{BREAK_EVEN:.1f} дБ")
ax.axhline(0, color="gray", lw=1)
ax.set(xlabel="входной SNR, дБ", ylabel="ΔSNR, дБ", title="Эффект фильтра в зависимости от входного SNR")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "delta_snr_vs_input_snr.png", dpi=130)
plt.close(fig)

# %% 12. Параметры запуска для воспроизводимости
params = dict(noise_type=NOISE, levels=LEVELS, sample_rate=SR, phrases=PHRASES,
              filter=dict(kind="butterworth_bandstop", order=ORDER, f_low_hz=F_LOW, f_high_hz=F_HIGH,
                          peak_noise_hz=F_PEAK, zero_phase="sosfiltfilt"),
              break_even_input_snr_db=round(float(BREAK_EVEN), 2))
(OUT / "run_parameters.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nГотово. Результаты в папке: {OUT.resolve()}")
