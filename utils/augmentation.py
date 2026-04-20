"""
ASVspoof 2019 PA Spoof Generation Script

This script generates replay attack spoofed samples by convolving clean audio
with device impulse responses (higher harmonic frequency responses - HHFRs)
obtained from real replay devices.

The process simulates:
1. Recording effects (capturing audio with a device)
2. Loudspeaker effects (replaying through device, including non-linearities)
3. Acoustic environment effects (room reverb, distance)

Based on ASVspoof 2019 PA database simulation methodology.
"""

import numpy as np
import scipy.io as sio
import scipy.signal as signal
import soundfile as sf
import os
from pathlib import Path
from tqdm import tqdm

class ASVspoofPASpoofGenerator:
    def __init__(self, device_ir_dir_b, device_ir_dir_c):
        """
        Initialize the spoof generator.
        
        Args:
            device_ir_dir_b: Path to directory containing B quality device IRs
            device_ir_dir_c: Path to directory containing C quality device IRs
        """
        self.device_ir_dir_b = Path(device_ir_dir_b)
        self.device_ir_dir_c = Path(device_ir_dir_c)
        
        # Device mapping as provided
        self.device_mapping_b = {
            'BT2_L.mat': 'S1.mat',
            'BT4_L.mat': 'S2.mat',
            'H1_L.mat': 'S3.mat',
            'H2_H.mat': 'S4.mat',
            'M10_L.mat': 'S5.mat',
            'LS4_L.mat': 'S6.mat',
            'LS1_H.mat': 'U1.mat',
            'LS2_L.mat': 'U2.mat',
            'LS5_H.mat': 'U3.mat',
            'LS6_L.mat': 'U4.mat'
        }
        
        self.device_mapping_c = {
            'BT1_H.mat': 'S1.mat',
            'BT3_H.mat': 'S2.mat',
            'LS3_H.mat': 'S3.mat',
            'LT3_H.mat': 'S4.mat',
            'LT4_L.mat': 'S5.mat',
            'M11_H.mat': 'S6.mat',
            'M12_L.mat': 'S7.mat',
            'M15_H.mat': 'S8.mat',
            'M16_L.mat': 'S9.mat',
            'M19_H.mat': 'S10.mat',
            'M1_H.mat': 'S11.mat',
            'M20_L.mat': 'S12.mat',
            'M2_L.mat': 'S13.mat',
            'M3_H.mat': 'S14.mat',
            'M4_L.mat': 'S15.mat',
            'M5_H.mat': 'S16.mat',
            'M9_H.mat': 'S17.mat',
            'T1_H.mat': 'S18.mat',
            'T2_L.mat': 'S19.mat',
            'BT5_H.mat': 'U1.mat',
            'BT6_L.mat': 'U2.mat',
            'LT1_H.mat': 'U3.mat',
            'LT2_L.mat': 'U4.mat',
            'M13_H.mat': 'U5.mat',
            'M17_H.mat': 'U6.mat',
            'M18_L.mat': 'U7.mat',
            'M22_H.mat': 'U8.mat',
            'M23_L.mat': 'U9.mat',
            'M25_L.mat': 'U10.mat',
            'M8_L.mat': 'U11.mat'
        }
        
        self.device_irs_b = {}
        self.device_irs_c = {}
        
    def load_device_impulse_responses(self):
        """Load all device impulse responses from .mat files"""
        print("Loading device impulse responses...")
        
        # Load B quality devices
        for device_file, device_id in self.device_mapping_b.items():
            mat_path = self.device_ir_dir_b / device_file
            if mat_path.exists():
                mat_data = sio.loadmat(mat_path)
                # The IR data is typically stored in a specific key
                # Common keys: 'h_air', 'ir', 'impulse_response', 'RIR', or similar
                # We need to find the actual data key
                ir_data = self._extract_ir_from_mat(mat_data)
                self.device_irs_b[device_id] = ir_data
                print(f"  Loaded B/{device_file} -> {device_id}")
            else:
                print(f"  WARNING: {mat_path} not found!")
        
        # Load C quality devices
        for device_file, device_id in self.device_mapping_c.items():
            mat_path = self.device_ir_dir_c / device_file
            if mat_path.exists():
                mat_data = sio.loadmat(mat_path)
                ir_data = self._extract_ir_from_mat(mat_data)
                self.device_irs_c[device_id] = ir_data
                print(f"  Loaded C/{device_file} -> {device_id}")
            else:
                print(f"  WARNING: {mat_path} not found!")
    
    def _extract_ir_from_mat(self, mat_data):
        """
        Extract impulse response data from .mat file.
        The IR could be stored under different keys depending on how it was saved.
        """
        # Remove MATLAB metadata keys
        keys = [k for k in mat_data.keys() if not k.startswith('__')]
        
        if len(keys) == 0:
            raise ValueError("No data found in .mat file")
        
        # Common IR key names
        possible_keys = ['h_air', 'ir', 'IR', 'impulse_response', 'h', 'rir', 'RIR', 
                        'filter', 'hhfr', 'HHFR', 'kernels', 'hammerstein']
        
        for key in possible_keys:
            if key in mat_data:
                data = mat_data[key]
                if isinstance(data, np.ndarray):
                    return data
        
        # If no standard key found, use the first available key
        first_key = keys[0]
        print(f"    Using key '{first_key}' for IR data")
        return mat_data[first_key]
    
    def apply_device_nonlinearity(self, audio, device_ir, original_sr=16000, ir_sr=96000):
        """
        Apply device non-linearity using Hammerstein model (HHFR convolution).
        
        The device IR typically contains multiple kernels (H1-H5) representing
        linear and non-linear components.
        
        Args:
            audio: Input audio signal
            device_ir: Device impulse response (can be multi-channel for HHFR)
            original_sr: Original sampling rate of audio
            ir_sr: Sampling rate at which IR was measured
        
        Returns:
            Spoofed audio with device characteristics applied
        """
        # Resample audio to IR sampling rate if needed
        if original_sr != ir_sr:
            # Simple upsampling - in production, use proper resampling
            num_samples = int(len(audio) * ir_sr / original_sr)
            audio_resampled = signal.resample(audio, num_samples)
        else:
            audio_resampled = audio
        
        # Check if IR has multiple kernels (Hammerstein model)
        if device_ir.ndim == 1:
            # Single IR - simple convolution (linear only)
            output = signal.fftconvolve(audio_resampled, device_ir, mode='full')[:len(audio_resampled)]
        
        elif device_ir.ndim == 2:
            # Multiple kernels - apply Hammerstein model
            # Each column/row is a different order kernel (H1, H2, H3, H4, H5)
            
            # Determine if kernels are in rows or columns
            if device_ir.shape[0] > device_ir.shape[1]:
                # Kernels are in columns
                n_kernels = device_ir.shape[1]
                kernels = [device_ir[:, i] for i in range(n_kernels)]
            else:
                # Kernels are in rows
                n_kernels = device_ir.shape[0]
                kernels = [device_ir[i, :] for i in range(n_kernels)]
            
            # Apply Hammerstein model: sum of convolutions of audio^n with kernel n
            output = np.zeros(len(audio_resampled))
            
            for n, kernel in enumerate(kernels[:5]):  # Use up to 5 kernels
                # Raise audio to power (n+1) for non-linear modeling
                audio_power = audio_resampled ** (n + 1)
                
                # Convolve with corresponding kernel
                conv_result = signal.fftconvolve(audio_power, kernel, mode='full')
                
                # Trim to original length and accumulate
                output += conv_result[:len(audio_resampled)]
        
        else:
            raise ValueError(f"Unexpected IR shape: {device_ir.shape}")
        
        # Normalize to prevent clipping
        if np.max(np.abs(output)) > 0:
            output = output / np.max(np.abs(output)) * 0.95
        
        # Resample back to original sampling rate if needed
        if original_sr != ir_sr:
            output = signal.resample(output, len(audio))
        
        return output
    
    def generate_spoof(self, audio_path, output_path, device_quality='B', 
                      device_id='S1', sample_rate=16000):
        """
        Generate a single spoofed audio file.
        
        Args:
            audio_path: Path to clean/bonafide audio file
            output_path: Path to save spoofed audio
            device_quality: 'B' (high quality) or 'C' (low quality)
            device_id: Device identifier (e.g., 'S1', 'U1')
            sample_rate: Target sampling rate (default 16000 Hz)
        """
        # Load clean audio
        audio, sr = sf.read(audio_path)
        
        # Resample if needed
        if sr != sample_rate:
            num_samples = int(len(audio) * sample_rate / sr)
            audio = signal.resample(audio, num_samples)
            sr = sample_rate
        
        # Convert to mono if stereo
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        
        # Get device IR
        if device_quality.upper() == 'B':
            if device_id not in self.device_irs_b:
                raise ValueError(f"Device {device_id} not found in B quality devices")
            device_ir = self.device_irs_b[device_id]
        elif device_quality.upper() == 'C':
            if device_id not in self.device_irs_c:
                raise ValueError(f"Device {device_id} not found in C quality devices")
            device_ir = self.device_irs_c[device_id]
        else:
            raise ValueError(f"Device quality must be 'B' or 'C', got {device_quality}")
        
        # Apply device non-linearity
        spoofed_audio = self.apply_device_nonlinearity(audio, device_ir, 
                                                       original_sr=sr, ir_sr=96000)
        
        # Save spoofed audio
        sf.write(output_path, spoofed_audio, sample_rate)
        
        return spoofed_audio
    
    def batch_generate_spoofs(self, input_dir, output_dir, device_quality='B',
                             device_ids=None, file_extension='.wav'):
        """
        Generate spoofs for all audio files in a directory.
        
        Args:
            input_dir: Directory containing clean audio files
            output_dir: Directory to save spoofed files
            device_quality: 'B' or 'C'
            device_ids: List of device IDs to use (if None, uses all available)
            file_extension: Audio file extension to process
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get list of audio files
        audio_files = list(input_dir.glob(f'*{file_extension}'))
        
        if len(audio_files) == 0:
            print(f"No {file_extension} files found in {input_dir}")
            return
        
        # Get available device IDs
        if device_ids is None:
            if device_quality.upper() == 'B':
                device_ids = list(self.device_irs_b.keys())
            else:
                device_ids = list(self.device_irs_c.keys())
        
        print(f"\nGenerating spoofs for {len(audio_files)} files using {len(device_ids)} devices...")
        
        # Generate spoofs
        for audio_file in tqdm(audio_files, desc="Processing files"):
            for device_id in device_ids:
                # Create output filename
                output_filename = f"{audio_file.stem}_{device_quality}{device_id}{file_extension}"
                output_path = output_dir / output_filename
                
                try:
                    self.generate_spoof(audio_file, output_path, 
                                      device_quality=device_quality,
                                      device_id=device_id)
                except Exception as e:
                    print(f"\nError processing {audio_file.name} with {device_id}: {e}")


def main():
    """Example usage"""
    
    # Set paths
    device_ir_dir_b = r"C:\Users\shive\Downloads\ASVspoof_2019_PA_IRs_devices\B"
    device_ir_dir_c = r"C:\Users\shive\Downloads\ASVspoof_2019_PA_IRs_devices\C"
    
    # Initialize generator
    generator = ASVspoofPASpoofGenerator(device_ir_dir_b, device_ir_dir_c)
    
    # Load all device impulse responses
    generator.load_device_impulse_responses()
    
    print(f"\nLoaded {len(generator.device_irs_b)} B-quality devices")
    print(f"Loaded {len(generator.device_irs_c)} C-quality devices")
    
    # Example: Generate a single spoof
    # generator.generate_spoof(
    #     audio_path="path/to/clean_audio.wav",
    #     output_path="path/to/spoofed_audio.wav",
    #     device_quality='B',
    #     device_id='S1'
    # )
    
    # Example: Batch process
    # generator.batch_generate_spoofs(
    #     input_dir="path/to/clean_audio_folder",
    #     output_dir="path/to/spoofed_audio_folder",
    #     device_quality='B',
    #     device_ids=['S1', 'S2', 'S3']  # or None for all devices
    # )
    
    print("\nGenerator ready! Use the methods above to generate spoofs.")
    print("\nExample usage:")
    print("  # Single file:")
    print("  generator.generate_spoof('input.wav', 'output.wav', 'B', 'S1')")
    print("\n  # Batch process:")
    print("  generator.batch_generate_spoofs('input_folder', 'output_folder', 'C')")


if __name__ == "__main__":
    main()
