import numpy as np
import matplotlib.pyplot as plt
import torch
from cfg import Config
import yaml
import pickle
import random
import os
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List


@dataclass
class PRILFMCPMResult:
    # PRI-LFM
    pdws: np.ndarray
    # CPM
    bits: np.ndarray
    bit_groups: np.ndarray
    symbol_indices: np.ndarray
    cpm_symbols: np.ndarray
    phase: np.ndarray
    baseband: np.ndarray
    passband: np.ndarray
    iq: np.ndarray
    sampled_t: Optional[np.ndarray] = None
    sample_mask: np.ndarray = None
    intra_pulse_cpm: bool = None


def prepare_seed(rand_seed):
    np.random.seed(rand_seed)
    random.seed(rand_seed)
    torch.manual_seed(rand_seed)
    torch.cuda.manual_seed_all(rand_seed)


def same_sum_random(original_list):
    target_sum = sum(original_list)
    n = len(original_list)
    
    while True:
        # Generate random positive integers
        result = np.random.randint(1, target_sum // n + 3, size=n)
        
        # Scale proportions to target sum
        proportions = result / result.sum()
        scaled = np.round(proportions * target_sum).astype(int)
        
        # Adjust rounding error
        diff = target_sum - sum(scaled)
        if abs(diff) < n:  # Reasonable adjustment
            # Distribute diff randomly to avoid zeros
            adjust_idx = np.random.choice(n, size=abs(diff), replace=False)
            if diff > 0:
                scaled[adjust_idx] += 1
            else:
                # Only subtract if >1
                candidates = np.where(scaled > 1)[0]
                if len(candidates) >= abs(diff):
                    sub_idx = np.random.choice(candidates, size=abs(diff), replace=False)
                    scaled[sub_idx] -= 1
        
        if sum(scaled) == target_sum and np.all(scaled > 0):
            return scaled.tolist()


def shuffle_numbers(nums):
    return random.sample(nums, len(nums))


def dwell_switch_sample(a, split, T):
    if split not in (2, 3, 4):
        raise ValueError("split must be 2, 3, or 4")
    if a < split:
        return None, None

    # Split a (same as before)
    base = a // split
    rem = a % split
    parts = [base] * split
    indices = random.sample(range(split), rem)
    for i in indices:
        parts[i] += 1

    # Find ALL solutions v[i] >= 1
    all_solutions = []

    def search(idx, remaining, sol):
        if idx == len(parts) - 1:
            last_a = parts[idx]
            if remaining % last_a == 0:
                v_last = remaining // last_a
                if v_last >= 1:
                    all_solutions.append(sol + [v_last])
            return

        ai = parts[idx]
        min_rest = sum(parts[j] for j in range(idx + 1, len(parts)))
        max_vi = (remaining - min_rest) // ai + 1

        for vi in range(1, max_vi):
            search(idx + 1, remaining - ai * vi, sol + [vi])

    search(0, T, [])

    if not all_solutions:
        return None, None

    # Filter diverse solutions (std > 1.5, avoid boring [20,20,20])
    diverse = [sol for sol in all_solutions if np.std(sol) > 1.5]

    if not diverse:
        diverse = all_solutions  # Fallback

    # Return random subset (up to 3)
    random.seed(42)
    subset = random.sample(diverse, min(3, len(diverse)))

    return parts, subset


def jitter_sample(std_dev, mean, target_floor_sum, seed=None, samples=16):
    n = samples
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=mean, scale=std_dev, size=n)

    # Center around target mean/std
    x -= np.mean(x)
    current_std = np.std(x)
    if current_std > 0:
        x *= std_dev / current_std
    x += mean

    # Enforce x > 1
    x = np.clip(x, 1.0001, None)

    floors = np.floor(x)
    shortfall = int(target_floor_sum - np.sum(floors))

    if shortfall > 0:
        frac = x - floors
        idx = np.argsort(frac)[-shortfall:]
        for i in idx:
            x[i] = floors[i] + 1.0001

    elif shortfall < 0:
        frac = x - floors
        idx = np.argsort(frac)[:abs(shortfall)]
        for i in idx:
            x[i] = floors[i] + 0.0001

    # print(np.floor(x).sum())
    return x


def find_first_ones_groups(arr):
    """Return indices where each group of 1s starts"""
    # Pad with 0, find rising edges (0->1)
    padded = np.concatenate([[0], arr.astype(int)])
    diff = np.diff(padded) > 0
    return np.nonzero(diff)[0]


class PRILFMCPMModulation:
    def __init__(self, pri_type, comm_modulation="cpm", configs=None):
        self.pri_type = pri_type.lower()
        self.params = {}
        self.configs = configs
        self.pri_seq = None
        self.toa = None
        self.init_params_setup()
        self.comm_modulation = comm_modulation

    def init_params_setup(self, params=None):
        # PRI
        self.pw = np.round(np.random.uniform(self.configs.pulse_width[0], self.configs.pulse_width[1]), decimals=1)
        self.pri_0 = np.round(np.random.uniform(self.configs.PRI_0[0], self.configs.PRI_0[1]), decimals=0)
        self.total_pulses = self.configs.N  # 16
        self.train_pulses = np.random.choice(self.configs.N_trains)
        # CPM
        if params is None:
            self.M = self.configs.M
            self.bits_total = self.configs.num_bits
            self.samples_per_symbol = self.configs.samples_per_symbol
        else:
            self.M = params["M"]
            self.bits_total = params["num_bits"]
            self.samples_per_symbol = params["samples_per_symbol"]

        self.bits_per_symbol = int(np.log2(self.M))  # k

        self.symbols_total = int(self.bits_total // self.bits_per_symbol)
        self.symbol_per_pulse = int(self.symbols_total // self.configs.N)
        # Sampling setup
        self.sampling()

        self.params = {"pw": self.pw, "pri_0": self.pri_0, "N_trains": self.train_pulses}
        self.pri_min = self.pri_0
        self.pri_max = np.round(np.random.uniform(self.configs.pri_max[0], self.configs.pri_max[1]), decimals=0)
        # LFM
        self.mu = self.configs.rf_bb / self.pw

        return self.params

    def sampling(self):
        # self.samples_per_symbol = self.configs.samples_per_symbol  # assume 2 or 4 fixed samples per symbol
        ## self.samples_per_pulse = 8
        # ==> [M=2, pulses=16, symbols=64, sample/symbol=2, symbol/pulse:4]
        # ==> [M=4, pulses=16, symbols=32, sample/symbol=4, symbol/pulse:2]

        self.samples_per_pulse = self.samples_per_symbol * self.symbol_per_pulse
        # 4 x 16 = 64 | 8 x 16 = 128
        self.samples_intra_pulses = self.samples_per_pulse * self.total_pulses
        # 256 - 64 = 192 (256//8=0 vs 64//8=0 => 192//8=0)  |  256 - 128 = 128
        self.samples_inter_gaps = self.configs.baseband_samples - self.samples_intra_pulses
        if self.samples_inter_gaps < 1:
            raise ValueError('samples_inter_gaps must bigger than 1')
        self.sample_rate = self.samples_per_pulse / self.pw
        self.symbol_rate = self.sample_rate / self.samples_per_symbol

    def calib_params(self):
        pri_min = self.pri_seq.min()
        ### pw
        self.duty_cycle = np.round(np.random.uniform(self.configs.duty_cycle[0], self.configs.duty_cycle[1]),
                                   decimals=1)
        self.pw = self.duty_cycle * pri_min

    def generate_pri(self):
        """Generalized: N_* + *_weights from params control all shapes"""
        pri_0 = self.pri_0
        N = self.total_pulses
        sample_mask = np.zeros(self.configs.baseband_samples)

        if self.pri_type == 'constant':
            samples_gap = self.samples_inter_gaps // self.total_pulses
            D = samples_gap * (1 / self.sample_rate)
            PRI_mean = D + self.pw
            pri = np.full(N, PRI_mean)
            start = 0
            for n in range(self.total_pulses):
                sample = samples_gap + self.samples_per_pulse
                end = start + sample
                for i in range(start, end - samples_gap):
                    sample_mask[i] = 1.0
                start = end
            self.params.update(PRI_mean=PRI_mean)

        elif self.pri_type == 'stagger':
            pri = np.zeros(self.total_pulses, dtype=float)
            # 16/4=4 or 16/8=2
            period = self.total_pulses / self.train_pulses
            samples_inter_gaps_period = self.samples_inter_gaps / period  # 192/4 = 48 or 192/2 = 96 (samples)
            # 48 or 96 = n/2 (a + l) => n=self.train_pulses => find a,l
            # 48 = 2(a+l) => a+l=24 => a=3,l=21 => [3, 9, 15, 21] samples
            # 96 = 4(a+l) => a+l=24 => a=5,l=19 => [5, 7, 9, 11, 13, 15, 17, 19]
            al = samples_inter_gaps_period / (self.train_pulses / 2)  # a + l
            if self.samples_inter_gaps == 192:
                if self.train_pulses == 4:
                    seq1 = shuffle_numbers([3, 9, 21, 15])
                    seq2 = shuffle_numbers([5, 11, 19, 13])
                    seq3 = shuffle_numbers([7, 9, 15, 17])
                    sample_gap_period = random.choice([seq1, seq2, seq3])
                elif self.train_pulses == 8:
                    sample_gap_period = random.choice([[5, 7, 9, 11, 13, 15, 17, 19], [5, 9, 7, 11, 15, 13, 19, 17]])
            elif self.samples_inter_gaps == 128:
                if self.train_pulses == 4:
                    seq1 = shuffle_numbers([2, 4, 8, 18])
                    # seq2 = shuffle_numbers([5, 6, 6, 15])
                    # seq3 = shuffle_numbers([9, 5, 7, 11])
                    # seq4 = shuffle_numbers([1, 9, 11, 11])
                    # seq5 = shuffle_numbers([6, 8, 8, 10])
                    sample_gap_period = same_sum_random(seq1)
                elif self.train_pulses == 8:
                    seq1 = shuffle_numbers([6, 10, 4, 12, 2, 4, 8, 18])
                    seq2 = shuffle_numbers([2, 7, 5, 17, 7, 11, 3, 12])
                    seq3 = shuffle_numbers([2, 8, 4, 15, 9, 9, 5, 12])
                    sample_gap_period = same_sum_random(seq2)
            start = 0
            for n in range(self.total_pulses):
                id = n % self.train_pulses
                pri[n] = sample_gap_period[id] * (1 / self.sample_rate) + self.pw  # us
                end = start + self.samples_per_pulse + sample_gap_period[id]
                for i in range(start, end):
                    if i < end - sample_gap_period[id]:
                        sample_mask[i] = 1
                start = end
            pri = np.array(pri)
            self.params.update(sample_gap_period=sample_gap_period)

        elif self.pri_type == 'jitter':  # Discrete Binned Jitter
            pri = np.zeros(self.total_pulses, dtype=float)
            mean = self.samples_inter_gaps // self.total_pulses
            std = np.round(np.random.uniform(self.configs.std_factor[0], self.configs.std_factor[1]), decimals=2) * mean
            samples = jitter_sample(std, mean, self.samples_inter_gaps, seed=None, samples=self.total_pulses)
            start = 0
            for n in range(self.total_pulses):
                pri[n] = self.pw + samples[n] * (1 / self.sample_rate)
                end = start + self.samples_per_pulse + int(samples[n])
                for i in range(start, end):
                    if i < end - samples[n]:
                        sample_mask[i] = 1
                start = end
            self.params.update(mean=mean, std=std)

        elif self.pri_type == 'dwell_switch':
            pri = np.zeros(self.total_pulses, dtype=float)
            dwell_lens, samples_len_seq = dwell_switch_sample(a=self.total_pulses, split=random.choice([2, 3, 4]),
                                                              T=self.samples_inter_gaps)
            samples_len = random.choice(samples_len_seq)
            start, start_pulse = 0, 0
            for j, dwell in enumerate(dwell_lens):
                for d in range(dwell):
                    n = start_pulse + d
                    pri[n] = self.pw + samples_len[j] * (1 / self.sample_rate)
                    end = start + self.samples_per_pulse + samples_len[j]
                    for i in range(start, end):
                        if i < end - samples_len[j]:
                            sample_mask[i] = 1
                    start = end
                start_pulse = n
            self.params.update(dwell_lens=dwell_lens, samples_len=samples_len)

        elif self.pri_type == 'sliding':
            pri = np.zeros(self.total_pulses, dtype=float)
            N_slides = random.choice(self.configs.N_slides)  # 12 16
            if self.samples_inter_gaps == 192:
                if N_slides == 10:
                    seq1 = np.arange(3, 23, 2).tolist()
                    seq2 = np.arange(7, 19, 2).tolist()
                    sample_gap_period = random.choice([seq1 + seq2, seq2 + seq1])
                elif N_slides == 12:
                    seq1 = np.arange(2, 26, 2).tolist()
                    seq2 = np.arange(6, 14, 2).tolist()
                    sample_gap_period = random.choice([seq1 + seq2, seq2 + seq1])
            elif self.samples_inter_gaps == 128:
                if N_slides == 10:
                    seq1 = np.arange(5, 15, 1).tolist()
                    seq2 = np.arange(3, 9, 1).tolist()
                    sample_gap_period = random.choice([seq1 + seq2, seq2 + seq1])
                elif N_slides == 12:
                    seq1 = np.arange(2, 14, 1).tolist()
                    seq2 = np.arange(8, 12, 1).tolist()
                    sample_gap_period = random.choice([seq1 + seq2, seq2 + seq1])
            start = 0
            for n in range(self.total_pulses):
                pri[n] = sample_gap_period[n] * (1 / self.sample_rate) + self.pw  # us
                end = start + self.samples_per_pulse + sample_gap_period[n]
                for i in range(start, end):
                    if i < end - sample_gap_period[n]:
                        sample_mask[i] = 1
                start = end
            pri = np.array(pri)
            self.params.update(sample_gap_period=sample_gap_period)

        elif self.pri_type == 'wobulated':
            pri = np.zeros(self.total_pulses, dtype=float)
            samples_gap = self.samples_inter_gaps // self.total_pulses  # 192/16 = 12 | 128/16= 8
            D = samples_gap * (1 / self.sample_rate)
            phase_scale = random.choice([1, 2, 3])
            phase = np.linspace(0, 4 * np.pi, phase_scale * self.total_pulses)
            amp = random.choice(self.configs.wob_amp)
            start = 0
            for n in range(self.total_pulses):
                sample = samples_gap + np.sin(phase[n * phase_scale]) * amp
                pri[n] = sample * (1 / self.sample_rate) + self.pw  # us
                end = start + self.samples_per_pulse + int(samples_gap + np.round(np.sin(phase[n * phase_scale]) * amp))
                for i in range(start, end):
                    if i < end - int(samples_gap + np.round(np.sin(phase[n * phase_scale]) * amp)):
                        sample_mask[i] = 1
                start = end
            pri = np.array(pri)
            self.params.update(phase=phase, amp=amp)

        else:
            raise ValueError(f"Unknown PRI type: {self.pri_type}")

        if pri.shape[0] != self.total_pulses:
            raise ValueError(f"Unqualified number of pulses !!! ===> {pri.shape[0]} | {self.pri_type}")
        # pri = np.round(pri, decimals=2)
        self.pri_seq = pri
        self.toa = np.cumsum(pri)  # N
        # self.calib_params()
        self.sample_mask = sample_mask

        return pri

    def generate_pdws(self, pw=1e-6, rf=10e9, amp=1.0):
        """Generate PDWs: [TOA, PW, PRI, RF, Amp] for EW """
        N = len(self.toa)
        pdws = np.zeros((N, 5))

        pdws[:, 0] = self.toa  # Time of Arrival (us)
        pdws[:, 1] = self.pw  # Pulse Width (us)
        pdws[:, 2] = self.pri_seq  # PRI (us, shifted)
        pdws[:, 3] = self.configs.rf_bb  # RF (Hz)
        pdws[:, 4] = amp  # Amplitude (linear)
        return pdws

    ### CPM
    @staticmethod
    def _gray_encode(n: int) -> int:
        return n ^ (n >> 1)

    @staticmethod
    def _bits_to_int(bits: np.ndarray) -> int:
        out = 0
        for b in bits:
            out = (out << 1) | int(b)
        return out

    def _prepare_bits(self, bits):
        arr = np.array(bits, dtype=int).flatten()
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError('Input bits must be 0 or 1')
        rem = len(arr) % self.bits_per_symbol
        if rem != 0:
            pad = self.bits_per_symbol - rem
            arr = np.concatenate([arr, np.zeros(pad, dtype=int)])
        return arr

    def _map_bits_to_symbols(self, bits: np.ndarray):
        groups = bits.reshape(-1, self.bits_per_symbol)
        raw_idx = np.array([self._bits_to_int(g) for g in groups], dtype=int)
        if self.configs.gray_map:
            idx = np.array([self._gray_encode(i) for i in raw_idx], dtype=int)
        else:
            idx = raw_idx.copy()
        cpm_symbols = 2 * idx - (self.M - 1)
        return groups, idx, cpm_symbols

    def _g(self, t: np.ndarray) -> np.ndarray:
        T = 1.0 / self.symbol_rate
        L = self.configs.pulse_length_symbols
        g = np.zeros_like(t, dtype=float)
        mask = (t >= 0) & (t <= L * T)
        # print((mask==False).sum())
        tm = t[mask]

        if self.configs.pulse_shape == 'rectangular':
            g[mask] = 1.0 / (2.0 * L * T)
        elif self.configs.pulse_shape == 'raised-cosine':
            g[mask] = (1.0 / (2.0 * L * T)) * (1.0 - np.cos(2.0 * np.pi * tm / (L * T)))
        return g

    def _q(self, t: np.ndarray) -> np.ndarray:
        # Pulse shaping
        T = 1.0 / self.symbol_rate
        L = self.configs.pulse_length_symbols
        grid = np.linspace(0.0, L * T, 4001)  # i:0.0 => LT= 1/symbol_rate or 3/symbol_rate
        #### define the pulse g(t):
        ggrid = self._g(grid)
        # print("---", ggrid.shape, (ggrid==0).sum())
        dt = grid[1] - grid[0]
        qgrid = np.zeros_like(grid)
        qgrid[1:] = np.cumsum((ggrid[:-1] + ggrid[1:]) * 0.5 * dt)
        return np.interp(t, grid, qgrid, left=0.0, right=0.5)

    def modulate_output(self, bits, intra_pulse_cpm=None):
        if intra_pulse_cpm is None:
            intra_pulse_cpm = self.configs.intra_pulse_cpm
        bits_arr = self._prepare_bits(bits)
        bit_groups, idx, cpm_symbols = self._map_bits_to_symbols(bits_arr)

        # --- Time grid
        N = self.configs.baseband_samples
        tm = np.arange(N) / self.sample_rate
        h = self.configs.modulation_index

        # --- LFM phase only inside pulses
        phase_LFM = np.zeros_like(tm)
        # toa_sec = self.toa * 1e-6
        pw_sec = self.pw * 1e-6
        pulse_len_samples = self.samples_per_pulse
        start_points = find_first_ones_groups(self.sample_mask)
        if len(start_points) != self.total_pulses:
            raise ValueError(
                f"len(start_points) != self.total_pulses !!!: {len(start_points)} vs {self.total_pulses} | {self.sample_mask}")
        for n in range(self.total_pulses):
            start = start_points[n]
            end = start + pulse_len_samples
            if end > N:
                end = N
            t_local = (tm[start:end] - self.toa[n]) * 1e-6  # s
            f_c = self.configs.rf_bb
            mu = self.configs.chirp_bw / pw_sec
            # print(f_c, mu, t_local)
            phase_LFM[start:end] += 2 * np.pi * (f_c * t_local + 0.5 * mu * t_local ** 2)
        self.phase_LFM = phase_LFM

        # --- CPM phase (two modes)
        if self.comm_modulation == "cpm":
            phase_CPM = np.zeros_like(tm)
            if not intra_pulse_cpm:
                # Continuous CPM (standard ISAC LFM-CPM, evolves in gaps)
                for k, Ik in enumerate(cpm_symbols):
                    phase_CPM += 2.0 * np.pi * h * Ik * self._q(tm - k / self.symbol_rate)
                theta = np.where(self.sample_mask, phase_LFM, 0.0) + phase_CPM

            else:
                pulse_mask = self.sample_mask.astype(bool)
                phase_CPM = np.zeros_like(tm)
                start_points = find_first_ones_groups(self.sample_mask)
                if len(start_points) != self.total_pulses:
                    raise ValueError("len(start_points) != self.total_pulses !!!")
                sym_pp = self.symbol_per_pulse
                last_phase = 0.0
                for p in range(self.total_pulses):
                    start = start_points[p]
                    end = min(start + self.samples_per_pulse, N)
                    # symbols assigned to this pulse
                    k0 = p * sym_pp
                    k1 = min((p + 1) * sym_pp, len(cpm_symbols))
                    pulse_syms = cpm_symbols[k0:k1]
                    # local time inside this pulse
                    t_local = np.arange(end - start) / self.sample_rate
                    # local CPM phase for this pulse, starting from last_phase
                    phi_local = np.full(end - start, last_phase, dtype=float)
                    # print(phi_local)
                    for k, Ik in enumerate(pulse_syms):
                        phi_local += 2.0 * np.pi * h * Ik * self._q(t_local - k / self.symbol_rate)
                        # print(t_local, k / self.symbol_rate)
                    phase_CPM[start:end] = phi_local
                    last_phase = phi_local[-1]
                    # freeze the following gap until next pulse
                    next_start = start_points[p + 1] if p + 1 < self.total_pulses else N
                    if end < next_start:
                        phase_CPM[end:next_start] = last_phase
            self.phase_CPM = phase_CPM
            self.phase_comm = phase_CPM
            self.phase = self.phase_LFM + self.phase_CPM

        elif self.comm_modulation == "psk":
            # PSK: constant phase over each symbol period within pulses
            phase_PSK = np.zeros_like(tm)
            phase_step = 2 * np.pi / self.M
            for p in range(self.total_pulses):
                start = start_points[p]
                end = start + pulse_len_samples
                if start >= N:
                    continue

                # symbols for this pulse
                k0 = p * self.symbol_per_pulse
                k1 = min(k0 + self.symbol_per_pulse, len(idx))
                pulse_idx = idx[k0:k1]

                t_pulse = tm[start:end]  # local time in this pulse
                T_symbol = 1 / self.symbol_rate
                sym_start_time = self.toa[p] * 1e-6  # pulse start in seconds
                # replicate each symbol phase over its symbol duration
                phase_p = np.zeros(len(t_pulse))
                for sym_i, sym_idx in enumerate(pulse_idx):
                    # t_sym_start = sym_start_time + sym_i * T_symbol
                    # t_sym_end = t_sym_start + T_symbol
                    # mask_sym = (t_pulse >= t_sym_start) & (t_pulse < t_sym_end)
                    phase_value = phase_step * sym_idx
                    phase_p[
                    self.samples_per_symbol * sym_i:self.samples_per_symbol * sym_i + self.samples_per_symbol] = phase_value

                phase_PSK[start:start + len(phase_p)] = phase_p

            # theta = np.where(pulse_mask, phase_LFM + phase_PSK, phase_LFM)
            self.phase_PSK = phase_PSK
            self.phase_comm = phase_PSK
            self.phase = self.phase_LFM + self.phase_PSK

        # --- Baseband IQ
        baseband = np.exp(1j * (self.phase))
        I, Q = np.real(baseband), np.imag(baseband)
        iq = np.column_stack([I, Q])

        # --- Result
        self.params.update(symbol_indices=idx, cpm_symbols=cpm_symbols, phase=self.phase, sampled_t=tm,
                           sample_mask=self.sample_mask, intra_pulse_cpm=intra_pulse_cpm)

        result = PRILFMCPMResult(
            pdws=self.generate_pdws(),
            bits=bits_arr,
            bit_groups=bit_groups,
            symbol_indices=idx,
            cpm_symbols=cpm_symbols,
            phase=self.phase,
            baseband=baseband,
            passband=None,
            iq=iq,
            sampled_t=tm,
            sample_mask=self.sample_mask,
            intra_pulse_cpm=intra_pulse_cpm
        )
        return result

    def visualize_modulation(self, result, figsize=(14, 10), filename=None):
        """
        Plot:
          1) Pulse layout (base on sample_mask and PRI)   2) phase_CPM
          3) phase_LFM                                     4) baseband IQ

        All plots share the same x-axis: sample index n = 0, ..., N-1
        """
        N = self.configs.baseband_samples
        t_us = result.sampled_t * 1e6  # in microseconds
        # IQ
        I = np.real(result.baseband)
        Q = np.imag(result.baseband)

        # --- Plot ---
        fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)

        # 1) Pulse layout (PRI / pulse on/off)
        ax = axes[0]
        ax.plot(np.arange(N), self.sample_mask, 'k', linewidth=1.5)
        ax.set_ylabel('Pulse (1 = ON)')
        ax.set_title('1. Pulse layout (PRI / TOA, baseband samples)')
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, alpha=0.5)

        # 2) Phase CPM or PSK
        ax = axes[1]
        ax.plot(np.arange(N), self.phase_comm, 'b', linewidth=1.2)
        ax.set_ylabel('Phase (CPM) [rad]')
        ax.set_title('2. CPM phase evolution (across pulses and gaps)')
        ax.grid(True, alpha=0.5)

        # 3) Phase LFM
        ax = axes[2]
        ax.plot(np.arange(N), self.phase_LFM, 'r', linewidth=1.2)
        ax.set_ylabel('Phase (LFM) [rad]')
        ax.set_title('3. LFM phase (only inside pulses)')
        ax.grid(True, alpha=0.5)

        # 4) Baseband IQ (I, Q)
        ax = axes[3]
        ax.plot(np.arange(N), I, 'b', linewidth=1.0, label='I')
        ax.plot(np.arange(N), Q, 'r', linewidth=1.0, label='Q')
        ax.set_ylabel('Baseband (I, Q)')
        ax.set_xlabel('Sample index n (0 to {})'.format(N - 1))
        ax.set_title('4. Analytic baseband IQ (PRI-LFM-CPM)')
        ax.grid(True, alpha=0.5)
        ax.legend()

        plt.suptitle('{} PRI-LFM-CPM waveform (M={}, h={})'.format(
            self.pri_type.upper(), self.M, self.configs.modulation_index))
        plt.tight_layout()

        if filename:
            plt.savefig(filename, dpi=150, bbox_inches='tight')

        plt.show()

    def awgn(self, iq_baseband, snr_db):
        iq_baseband = np.asarray(iq_baseband, dtype=float)

        if iq_baseband.ndim != 2 or iq_baseband.shape[1] != 2:
            raise ValueError("iq_baseband must have shape (S, 2) with columns [I, Q]")

        signal_power = np.mean(iq_baseband[:, 0] ** 2 + iq_baseband[:, 1] ** 2)
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear

        noise_i = np.sqrt(noise_power / 2.0) * np.random.randn(iq_baseband.shape[0])
        noise_q = np.sqrt(noise_power / 2.0) * np.random.randn(iq_baseband.shape[0])

        noisy_iq = np.empty_like(iq_baseband)
        noisy_iq[:, 0] = iq_baseband[:, 0] + noise_i
        noisy_iq[:, 1] = iq_baseband[:, 1] + noise_q
        return noisy_iq


if __name__ == '__main__':
    # Test script: 2x3 figure for all 6 types
    configs = Config("configs/pri_lfm_cpm_config.yaml")
    pri_types = ['constant', 'stagger', 'jitter', 'sliding', 'dwell_switch', 'wobulated']
    bits = np.random.randint(0, 2, configs.num_bits)

    for pri_type in pri_types:
        mod = PRILFMCPMModulation(pri_type=pri_type, configs=configs)
        pri = mod.generate_pri()
        # print(f"Mod: {pri_type} | pri: {pri.shape} | sample mask: {mod.sample_mask}")
    mod = PRILFMCPMModulation(pri_type='constant', configs=configs)
    mod.generate_pri()
    mod.generate_pdws()
    # 1) Continuous CPM (standard)
    res_cont = mod.modulate_output(bits, intra_pulse_cpm=False)
    mod.visualize_modulation(res_cont, filename="figs/pri_lfm_psk_cont.png")

    # 2) CPM-only-during-pulses (phase frozen in gaps)
    res_intra = mod.modulate_output(bits, intra_pulse_cpm=True)
    mod.visualize_modulation(res_intra, filename="figs/pri_lfm_psk_intra.png")

    ### data generation
    # gen = PRILFMCPMGeneration(configs=configs, output_path="dataset/pri_lfm_cpm")
    # gen.generation()