import torch
import torchaudio
from torch import nn


class AdaptiveComplexBeamformer(nn.Module):
    def __init__(self, num_mics, num_freq_bins, hidden_dim):
        super().__init__()
        self.num_mics = num_mics
        self.num_freq_bins = num_freq_bins

        # Parameter Estimator Network (processes multi-channel STFT directly)
        # Input channels = num_mics, output channels = real + imaginary weights
        self.param_estimator = nn.Sequential(
            nn.Conv2d(num_mics * 2, hidden_dim, kernel_size=3, padding='same'),
            nn.BatchNorm2d(hidden_dim),
            nn.ELU(),
            nn.Conv2d(hidden_dim, 2*num_mics, kernel_size=3, padding='same')  # Output real+imag weights
        )

    def forward(self, stft_audio):
        stft_audio = stft_audio.permute(1,0,2,3)  # [batch, num_mics, freq_bins, time]
        stft_real_imag = torch.view_as_real(stft_audio)  # Shape: [batch, num_mics, freq_bins, time, 2]
        stft_real_imag = stft_real_imag.permute(0, 1, 4, 2, 3)  # [batch, num_mics, 2, freq_bins, time]
        stft_real_imag = stft_real_imag.flatten(1, 2)  # Merge real/imag as separate input channels: [batch, num_mics*2, freq_bins, time]
        # Pass multi-channel input through the parameter estimator
        weight_map = self.param_estimator(stft_real_imag)  # [batch, 2 * num_mics, time, freq_bins]

        # Separate real and imaginary parts
        real_weights, imag_weights = torch.chunk(weight_map, 2, dim=1)  # Each: [batch, num_mics, freq_bins, time]
        complex_weights = torch.complex(real_weights, imag_weights)

        weighted_sum = torch.einsum('bmft,bmft->bft', stft_audio, complex_weights)
        return weighted_sum, complex_weights



class AudioDeepFakeDetectionModel(nn.Module):
    def __init__(self, input_channels, n_fft, hop_length, fs=44100):
        super().__init__()
        self.input_channels = input_channels
        self.fs = fs
        self.n_fft = n_fft
        self.hop_length = hop_length

        self.bm_weights = AdaptiveComplexBeamformer(num_mics=self.input_channels, num_freq_bins=self.n_fft//2 + 1, hidden_dim=64)
        self.tf_transform = torchaudio.transforms.Spectrogram(n_fft=self.n_fft, hop_length=self.hop_length, power=None)


        self.heatmap = nn.Sequential(
                nn.Conv2d(in_channels = 3, out_channels = 16,
                        kernel_size = (3,3), padding = "same", bias = False),
                nn.BatchNorm2d(16),
                nn.ELU(),
                nn.Conv2d(in_channels = 16, out_channels = 64,
                        kernel_size = (3,3), padding = "same", bias = False),
                nn.BatchNorm2d(64),
                nn.ELU(),
                nn.Conv2d(in_channels = 64, out_channels = 3, kernel_size = 1, padding = "same"),
                nn.Sigmoid()
            )  # from TASLP-WASPA paper for environmental cues


        # CNN model
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=(3, 1), padding="same")
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 1), padding="same")
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 1), padding="same")
        self.bn3 = nn.BatchNorm2d(128)

        self.max_pool1 = nn.MaxPool2d(kernel_size=(8, 1))
        self.avg_pool1 = nn.AvgPool2d(kernel_size=(8, 1))

        self.max_pool2 = nn.MaxPool2d(kernel_size=(8, 1))
        self.avg_pool2 = nn.AvgPool2d(kernel_size=(8, 1))

        self.max_pool3 = nn.MaxPool2d(kernel_size=(4, 1))
        self.avg_pool3 = nn.AvgPool2d(kernel_size=(4, 1))

        # RNN
        self.gru1 = nn.GRU(input_size=(self.n_fft//2)//2, hidden_size=64, bidirectional=True, batch_first = True)
        self.gru2 = nn.GRU(input_size=128, hidden_size=64, bidirectional=True, batch_first = True)

        # Linear mapping

        self.fc = nn.Linear(in_features=128, out_features=2)
        self.activation = nn.ELU()



    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        stft_audio = [self.tf_transform(mic) for mic in x]
        stft_audio = torch.stack(stft_audio, dim=1) # Shape: [num_mics, batch, freq_bins, time]
        weighted_sum, complex_weights = self.bm_weights(stft_audio)
        _mag2 = weighted_sum.real ** 2 + weighted_sum.imag ** 2  # |z|² — grad is 2·re, 2·im (safe)
        _mag  = torch.sqrt(_mag2 + 1e-12)                        # |z| with safe sqrt
        features = torch.stack([
            torch.log(_mag2 + 1e-6),                 # log-power  (no abs in gradient path)
            weighted_sum.imag / (_mag + 1e-8),        # sin(angle) = imag / |z|
            weighted_sum.real / (_mag + 1e-8),        # cos(angle) = real / |z|
        ], dim=1)

        hm = self.heatmap(features)
        features = features * hm


        # CNN
        features = self.activation(self.bn1(self.conv1(features)))
        features = self.max_pool1(features) + self.avg_pool1(features)

        features = self.activation(self.bn2(self.conv2(features)))
        features = self.max_pool2(features) + self.avg_pool2(features)

        features = self.activation(self.bn3(self.conv3(features)))
        features = self.max_pool3(features) + self.avg_pool3(features)

        features = features.permute(0, 3, 2, 1)
        features = features.reshape(features.shape[0], features.shape[1], -1)

        features, _ = self.gru1(features)
        features, _ = self.gru2(features)

        latent = features[:, -1, :]
        logits = self.fc(latent)

        return logits, complex_weights, latent
