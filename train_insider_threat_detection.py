"""
Unsupervised Deep Learning for Insider Threat Detection
Training Script for LSTM and Autoencoder Models

This script implements the architecture described in the paper:
- LSTM-based sequence model for event sequences
- Autoencoder for aggregated user profile features
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    """Configuration for the insider threat detection models"""
    
    # Data paths
    DATA_PATH = "normalized_logs.json"  # Path to normalized log data
    MODEL_SAVE_PATH = "models/"
    
    # LSTM Configuration
    LSTM_EMBEDDING_DIM = 16
    LSTM_HIDDEN_SIZE = 128
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.2
    SEQUENCE_LENGTH = 50
    
    # Autoencoder Configuration
    AUTOENCODER_LAYER_SIZES = [100, 128, 64, 32]  # encoder layers (input to bottleneck)
    AUTOENCODER_DROPOUT = 0.15
    
    # Training Configuration
    BATCH_SIZE = 64
    LSTM_BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 30
    VALIDATION_SPLIT = 0.2
    
    # Feature Engineering
    AGGREGATION_WINDOW = '1H'  # 1 hour windows for profile aggregation
    MIN_SEQUENCE_LENGTH = 10
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Anomaly Detection
    ANOMALY_PERCENTILE = 95  # Use 95th percentile as threshold


class LogNormalizer:
    """Handles log normalization and feature extraction"""
    
    def __init__(self):
        self.event_type_encoder = LabelEncoder()
        self.user_encoder = LabelEncoder()
        self.source_ip_encoder = LabelEncoder()
        self.dest_ip_encoder = LabelEncoder()
        self.resource_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def load_and_normalize_logs(self, file_path: str) -> pd.DataFrame:
        """Load logs from JSON file and normalize"""
        logger.info(f"Loading logs from {file_path}")
        
        # Load JSON logs
        with open(file_path, 'r') as f:
            logs = [json.loads(line) for line in f]
        
        df = pd.DataFrame(logs)
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Extract temporal features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_night'] = df['hour'].isin(range(0, 6)).astype(int)
        
        # Handle missing values
        df['user_id'] = df['user_id'].fillna('unknown')
        df['source_ip'] = df['source_ip'].fillna('0.0.0.0')
        df['dest_ip'] = df['dest_ip'].fillna('0.0.0.0')
        df['resource'] = df['resource'].fillna('unknown')
        df['data_volume'] = df['data_volume'].fillna(0)
        
        # Log transform for data volume
        df['data_volume_log'] = np.log1p(df['data_volume'])
        
        # Encode categorical features
        df['event_type_idx'] = self.event_type_encoder.fit_transform(df['event_type'])
        df['user_idx'] = self.user_encoder.fit_transform(df['user_id'])
        df['source_ip_idx'] = self.source_ip_encoder.fit_transform(df['source_ip'])
        df['dest_ip_idx'] = self.dest_ip_encoder.fit_transform(df['dest_ip'])
        df['resource_idx'] = self.resource_encoder.fit_transform(df['resource'])
        
        # Create success flag (1 for success, 0 for failure/blocked)
        df['success'] = df['result'].apply(lambda x: 1 if x == 'success' else 0)
        
        logger.info(f"Loaded {len(df)} log events")
        logger.info(f"Unique users: {df['user_id'].nunique()}")
        logger.info(f"Unique event types: {df['event_type'].nunique()}")
        
        return df


class SequenceDataset(Dataset):
    """Dataset for LSTM sequence model"""
    
    def __init__(self, sequences: List[torch.Tensor], labels: List[torch.Tensor]):
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def create_sequences(df: pd.DataFrame, config: Config) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int]]:
    """Create sequences for LSTM training"""
    logger.info("Creating event sequences per user...")
    
    sequences = []
    labels = []
    lengths = []
    
    # Group by user
    for user_id, user_df in df.groupby('user_idx'):
        user_df = user_df.sort_values('timestamp')
        
        if len(user_df) < config.MIN_SEQUENCE_LENGTH:
            continue
        
        # Create feature vectors for each event
        event_features = []
        for _, row in user_df.iterrows():
            features = [
                row['event_type_idx'],
                row['source_ip_idx'],
                row['dest_ip_idx'],
                row['resource_idx'],
                row['data_volume_log'],
                row['hour'],
                row['day_of_week'],
                row['is_weekend'],
                row['is_night'],
                row['success']
            ]
            event_features.append(features)
        
        event_features = np.array(event_features, dtype=np.float32)
        
        # Create sliding window sequences
        for i in range(len(event_features) - config.SEQUENCE_LENGTH):
            seq = event_features[i:i+config.SEQUENCE_LENGTH]
            next_event = event_features[i+config.SEQUENCE_LENGTH]
            
            sequences.append(torch.FloatTensor(seq))
            labels.append(torch.FloatTensor(next_event))
            lengths.append(config.SEQUENCE_LENGTH)
    
    logger.info(f"Created {len(sequences)} sequences")
    return sequences, labels, lengths


class LSTMSequenceModel(nn.Module):
    """LSTM model for sequence-based anomaly detection"""
    
    def __init__(self, config: Config, vocab_sizes: Dict[str, int]):
        super(LSTMSequenceModel, self).__init__()
        
        self.config = config
        
        # Embedding layers for categorical features
        self.event_type_embedding = nn.Embedding(
            vocab_sizes['event_type'], 
            config.LSTM_EMBEDDING_DIM
        )
        self.source_ip_embedding = nn.Embedding(
            vocab_sizes['source_ip'], 
            config.LSTM_EMBEDDING_DIM
        )
        self.dest_ip_embedding = nn.Embedding(
            vocab_sizes['dest_ip'], 
            config.LSTM_EMBEDDING_DIM
        )
        self.resource_embedding = nn.Embedding(
            vocab_sizes['resource'], 
            config.LSTM_EMBEDDING_DIM
        )
        
        # Input size: 4 embeddings + 6 numeric features
        self.input_size = (config.LSTM_EMBEDDING_DIM * 4) + 6
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_NUM_LAYERS,
            dropout=config.LSTM_DROPOUT if config.LSTM_NUM_LAYERS > 1 else 0,
            batch_first=True
        )
        
        # Output layers for next event prediction
        self.fc_event_type = nn.Linear(config.LSTM_HIDDEN_SIZE, vocab_sizes['event_type'])
        self.fc_source_ip = nn.Linear(config.LSTM_HIDDEN_SIZE, vocab_sizes['source_ip'])
        self.fc_dest_ip = nn.Linear(config.LSTM_HIDDEN_SIZE, vocab_sizes['dest_ip'])
        self.fc_resource = nn.Linear(config.LSTM_HIDDEN_SIZE, vocab_sizes['resource'])
        self.fc_numeric = nn.Linear(config.LSTM_HIDDEN_SIZE, 6)  # 6 numeric features
        
    def forward(self, x):
        """
        x: (batch_size, seq_len, 10) where features are:
           [event_type_idx, source_ip_idx, dest_ip_idx, resource_idx, 
            data_volume_log, hour, day_of_week, is_weekend, is_night, success]
        """
        batch_size, seq_len, _ = x.shape
        
        # Extract categorical indices (convert to long for embeddings)
        event_type_idx = x[:, :, 0].long()
        source_ip_idx = x[:, :, 1].long()
        dest_ip_idx = x[:, :, 2].long()
        resource_idx = x[:, :, 3].long()
        
        # Extract numeric features
        numeric_features = x[:, :, 4:]
        
        # Get embeddings
        event_type_emb = self.event_type_embedding(event_type_idx)
        source_ip_emb = self.source_ip_embedding(source_ip_idx)
        dest_ip_emb = self.dest_ip_embedding(dest_ip_idx)
        resource_emb = self.resource_embedding(resource_idx)
        
        # Concatenate embeddings and numeric features
        lstm_input = torch.cat([
            event_type_emb,
            source_ip_emb,
            dest_ip_emb,
            resource_emb,
            numeric_features
        ], dim=2)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(lstm_input)
        
        # Use the last hidden state for prediction
        last_hidden = lstm_out[:, -1, :]
        
        # Predict next event
        event_type_pred = self.fc_event_type(last_hidden)
        source_ip_pred = self.fc_source_ip(last_hidden)
        dest_ip_pred = self.fc_dest_ip(last_hidden)
        resource_pred = self.fc_resource(last_hidden)
        numeric_pred = self.fc_numeric(last_hidden)
        
        return {
            'event_type': event_type_pred,
            'source_ip': source_ip_pred,
            'dest_ip': dest_ip_pred,
            'resource': resource_pred,
            'numeric': numeric_pred
        }
    
    def compute_anomaly_score(self, x, target):
        """Compute anomaly score as negative log likelihood"""
        predictions = self.forward(x)
        
        # Extract target values
        event_type_target = target[:, 0].long()
        source_ip_target = target[:, 1].long()
        dest_ip_target = target[:, 2].long()
        resource_target = target[:, 3].long()
        numeric_target = target[:, 4:]
        
        # Compute losses (negative log likelihoods)
        ce_loss = nn.CrossEntropyLoss(reduction='none')
        mse_loss = nn.MSELoss(reduction='none')
        
        event_type_loss = ce_loss(predictions['event_type'], event_type_target)
        source_ip_loss = ce_loss(predictions['source_ip'], source_ip_target)
        dest_ip_loss = ce_loss(predictions['dest_ip'], dest_ip_target)
        resource_loss = ce_loss(predictions['resource'], resource_target)
        numeric_loss = mse_loss(predictions['numeric'], numeric_target).mean(dim=1)
        
        # Combined anomaly score
        anomaly_score = (event_type_loss + source_ip_loss + dest_ip_loss + 
                        resource_loss + numeric_loss)
        
        return anomaly_score


class ProfileDataset(Dataset):
    """Dataset for autoencoder profile model"""
    
    def __init__(self, features: np.ndarray):
        self.features = torch.FloatTensor(features)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx]


def create_profile_features(df: pd.DataFrame, config: Config) -> Tuple[np.ndarray, StandardScaler]:
    """Create aggregated profile features per user per time window"""
    logger.info("Creating aggregated profile features...")
    
    # Set timestamp as index for resampling
    df_copy = df.copy()
    df_copy['timestamp'] = pd.to_datetime(df_copy['timestamp'])
    
    profile_features = []
    
    # Group by user and time window
    for user_id, user_df in df_copy.groupby('user_idx'):
        # Resample by time window
        user_df = user_df.set_index('timestamp')
        
        for window_start, window_df in user_df.resample(config.AGGREGATION_WINDOW):
            if len(window_df) == 0:
                continue
            
            # Aggregate features
            features = {
                # Event counts by type
                'num_events': len(window_df),
                'num_unique_event_types': window_df['event_type'].nunique(),
                'num_logons': (window_df['event_type'] == 'logon').sum(),
                'num_file_access': (window_df['event_type'] == 'file_access').sum(),
                'num_network_connections': (window_df['event_type'] == 'network_connection').sum(),
                
                # Data transfer
                'total_bytes': window_df['data_volume'].sum(),
                'max_bytes': window_df['data_volume'].max(),
                'mean_bytes': window_df['data_volume'].mean(),
                
                # Network behavior
                'num_unique_dest_ips': window_df['dest_ip'].nunique(),
                'num_unique_source_ips': window_df['source_ip'].nunique(),
                'num_unique_resources': window_df['resource'].nunique(),
                
                # Success/failure rates
                'success_rate': window_df['success'].mean(),
                'num_failures': (window_df['success'] == 0).sum(),
                
                # Temporal patterns
                'avg_hour': window_df['hour'].mean(),
                'std_hour': window_df['hour'].std(),
                'night_activity_ratio': window_df['is_night'].mean(),
                'weekend_activity_ratio': window_df['is_weekend'].mean(),
                
                # Event diversity
                'event_type_entropy': -sum(
                    p * np.log(p) for p in window_df['event_type'].value_counts(normalize=True)
                    if p > 0
                ),
            }
            
            profile_features.append(list(features.values()))
    
    profile_features = np.array(profile_features, dtype=np.float32)
    
    # Handle NaN and inf values
    profile_features = np.nan_to_num(profile_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize features
    scaler = StandardScaler()
    profile_features = scaler.fit_transform(profile_features)
    
    logger.info(f"Created {len(profile_features)} profile feature vectors")
    logger.info(f"Profile feature dimension: {profile_features.shape[1]}")
    
    return profile_features, scaler


class Autoencoder(nn.Module):
    """Autoencoder for profile-based anomaly detection"""
    
    def __init__(self, input_dim: int, config: Config):
        super(Autoencoder, self).__init__()
        
        # Build encoder
        encoder_layers = []
        prev_size = input_dim
        
        for size in config.AUTOENCODER_LAYER_SIZES:
            encoder_layers.extend([
                nn.Linear(prev_size, size),
                nn.ReLU(),
                nn.Dropout(config.AUTOENCODER_DROPOUT)
            ])
            prev_size = size
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Build decoder (mirror of encoder)
        decoder_layers = []
        layer_sizes = [input_dim] + config.AUTOENCODER_LAYER_SIZES
        
        for i in range(len(layer_sizes) - 1, 0, -1):
            decoder_layers.extend([
                nn.Linear(layer_sizes[i], layer_sizes[i-1]),
                nn.ReLU() if i > 1 else nn.Identity(),
                nn.Dropout(config.AUTOENCODER_DROPOUT) if i > 1 else nn.Identity()
            ])
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def compute_anomaly_score(self, x):
        """Compute reconstruction error as anomaly score"""
        reconstructed = self.forward(x)
        mse = torch.mean((x - reconstructed) ** 2, dim=1)
        return mse


def train_lstm_model(model: LSTMSequenceModel, 
                     train_loader: DataLoader, 
                     val_loader: DataLoader,
                     config: Config) -> Dict:
    """Train the LSTM sequence model"""
    logger.info("Training LSTM sequence model...")
    
    model = model.to(config.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(config.NUM_EPOCHS):
        # Training
        model.train()
        epoch_train_loss = 0
        
        for batch_idx, (sequences, targets) in enumerate(train_loader):
            sequences = sequences.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            optimizer.zero_grad()
            
            predictions = model(sequences)
            
            # Extract targets
            event_type_target = targets[:, 0].long()
            source_ip_target = targets[:, 1].long()
            dest_ip_target = targets[:, 2].long()
            resource_target = targets[:, 3].long()
            numeric_target = targets[:, 4:]
            
            # Compute losses
            loss_event = ce_loss_fn(predictions['event_type'], event_type_target)
            loss_source = ce_loss_fn(predictions['source_ip'], source_ip_target)
            loss_dest = ce_loss_fn(predictions['dest_ip'], dest_ip_target)
            loss_resource = ce_loss_fn(predictions['resource'], resource_target)
            loss_numeric = mse_loss_fn(predictions['numeric'], numeric_target)
            
            # Combined loss
            loss = loss_event + loss_source + loss_dest + loss_resource + loss_numeric
            
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        epoch_val_loss = 0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(config.DEVICE)
                targets = targets.to(config.DEVICE)
                
                predictions = model(sequences)
                
                event_type_target = targets[:, 0].long()
                source_ip_target = targets[:, 1].long()
                dest_ip_target = targets[:, 2].long()
                resource_target = targets[:, 3].long()
                numeric_target = targets[:, 4:]
                
                loss_event = ce_loss_fn(predictions['event_type'], event_type_target)
                loss_source = ce_loss_fn(predictions['source_ip'], source_ip_target)
                loss_dest = ce_loss_fn(predictions['dest_ip'], dest_ip_target)
                loss_resource = ce_loss_fn(predictions['resource'], resource_target)
                loss_numeric = mse_loss_fn(predictions['numeric'], numeric_target)
                
                loss = loss_event + loss_source + loss_dest + loss_resource + loss_numeric
                epoch_val_loss += loss.item()
        
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        logger.info(f"Epoch {epoch+1}/{config.NUM_EPOCHS} - "
                   f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 
                      Path(config.MODEL_SAVE_PATH) / 'lstm_best.pth')
            logger.info(f"Saved best model with val loss: {best_val_loss:.4f}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }


def train_autoencoder_model(model: Autoencoder,
                           train_loader: DataLoader,
                           val_loader: DataLoader,
                           config: Config) -> Dict:
    """Train the autoencoder profile model"""
    logger.info("Training Autoencoder profile model...")
    
    model = model.to(config.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.MSELoss()
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(config.NUM_EPOCHS):
        # Training
        model.train()
        epoch_train_loss = 0
        
        for batch in train_loader:
            batch = batch.to(config.DEVICE)
            
            optimizer.zero_grad()
            
            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)
            
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        epoch_val_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(config.DEVICE)
                reconstructed = model(batch)
                loss = loss_fn(reconstructed, batch)
                epoch_val_loss += loss.item()
        
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        logger.info(f"Epoch {epoch+1}/{config.NUM_EPOCHS} - "
                   f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(),
                      Path(config.MODEL_SAVE_PATH) / 'autoencoder_best.pth')
            logger.info(f"Saved best model with val loss: {best_val_loss:.4f}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }


def compute_anomaly_thresholds(lstm_model: LSTMSequenceModel,
                               autoencoder_model: Autoencoder,
                               val_sequences: List[torch.Tensor],
                               val_labels: List[torch.Tensor],
                               val_profiles: np.ndarray,
                               config: Config) -> Dict:
    """Compute anomaly detection thresholds from validation data"""
    logger.info("Computing anomaly thresholds...")
    
    lstm_model.eval()
    autoencoder_model.eval()
    
    # LSTM scores
    lstm_scores = []
    with torch.no_grad():
        for seq, target in zip(val_sequences, val_labels):
            seq = seq.unsqueeze(0).to(config.DEVICE)
            target = target.unsqueeze(0).to(config.DEVICE)
            score = lstm_model.compute_anomaly_score(seq, target)
            lstm_scores.append(score.item())
    
    lstm_threshold = np.percentile(lstm_scores, config.ANOMALY_PERCENTILE)
    
    # Autoencoder scores
    ae_scores = []
    val_profiles_tensor = torch.FloatTensor(val_profiles).to(config.DEVICE)
    with torch.no_grad():
        for i in range(0, len(val_profiles_tensor), config.BATCH_SIZE):
            batch = val_profiles_tensor[i:i+config.BATCH_SIZE]
            scores = autoencoder_model.compute_anomaly_score(batch)
            ae_scores.extend(scores.cpu().numpy())
    
    ae_threshold = np.percentile(ae_scores, config.ANOMALY_PERCENTILE)
    
    logger.info(f"LSTM anomaly threshold (95th percentile): {lstm_threshold:.4f}")
    logger.info(f"Autoencoder anomaly threshold (95th percentile): {ae_threshold:.4f}")
    
    return {
        'lstm_threshold': lstm_threshold,
        'autoencoder_threshold': ae_threshold,
        'lstm_scores': lstm_scores,
        'autoencoder_scores': ae_scores
    }


def main():
    """Main training pipeline"""
    config = Config()
    
    # Create model save directory
    Path(config.MODEL_SAVE_PATH).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Using device: {config.DEVICE}")
    
    # Step 1: Load and normalize logs
    normalizer = LogNormalizer()
    df = normalizer.load_and_normalize_logs(config.DATA_PATH)
    
    # Step 2: Create sequences for LSTM
    sequences, labels, lengths = create_sequences(df, config)
    
    # Split into train/val
    train_seqs, val_seqs, train_labels, val_labels = train_test_split(
        sequences, labels, test_size=config.VALIDATION_SPLIT, random_state=42
    )
    
    # Create dataloaders
    train_dataset = SequenceDataset(train_seqs, train_labels)
    val_dataset = SequenceDataset(val_seqs, val_labels)
    
    train_loader_lstm = DataLoader(
        train_dataset, 
        batch_size=config.LSTM_BATCH_SIZE, 
        shuffle=True
    )
    val_loader_lstm = DataLoader(
        val_dataset, 
        batch_size=config.LSTM_BATCH_SIZE
    )
    
    # Step 3: Create profile features for Autoencoder
    profile_features, scaler = create_profile_features(df, config)
    
    # Split into train/val
    train_profiles, val_profiles = train_test_split(
        profile_features, test_size=config.VALIDATION_SPLIT, random_state=42
    )
    
    # Create dataloaders
    train_dataset_ae = ProfileDataset(train_profiles)
    val_dataset_ae = ProfileDataset(val_profiles)
    
    train_loader_ae = DataLoader(
        train_dataset_ae,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )
    val_loader_ae = DataLoader(
        val_dataset_ae,
        batch_size=config.BATCH_SIZE
    )
    
    # Step 4: Initialize models
    vocab_sizes = {
        'event_type': len(normalizer.event_type_encoder.classes_),
        'source_ip': len(normalizer.source_ip_encoder.classes_),
        'dest_ip': len(normalizer.dest_ip_encoder.classes_),
        'resource': len(normalizer.resource_encoder.classes_)
    }
    
    lstm_model = LSTMSequenceModel(config, vocab_sizes)
    logger.info(f"LSTM Model: {sum(p.numel() for p in lstm_model.parameters())} parameters")
    
    autoencoder_model = Autoencoder(profile_features.shape[1], config)
    logger.info(f"Autoencoder Model: {sum(p.numel() for p in autoencoder_model.parameters())} parameters")
    
    # Step 5: Train LSTM model
    lstm_history = train_lstm_model(lstm_model, train_loader_lstm, val_loader_lstm, config)
    
    # Step 6: Train Autoencoder model
    ae_history = train_autoencoder_model(autoencoder_model, train_loader_ae, val_loader_ae, config)
    
    # Step 7: Load best models
    lstm_model.load_state_dict(torch.load(Path(config.MODEL_SAVE_PATH) / 'lstm_best.pth'))
    autoencoder_model.load_state_dict(torch.load(Path(config.MODEL_SAVE_PATH) / 'autoencoder_best.pth'))
    
    # Step 8: Compute anomaly thresholds
    thresholds = compute_anomaly_thresholds(
        lstm_model, autoencoder_model,
        val_seqs, val_labels, val_profiles,
        config
    )
    
    # Step 9: Save artifacts
    artifacts = {
        'normalizer': normalizer,
        'scaler': scaler,
        'vocab_sizes': vocab_sizes,
        'thresholds': thresholds,
        'config': config,
        'lstm_history': lstm_history,
        'ae_history': ae_history
    }
    
    with open(Path(config.MODEL_SAVE_PATH) / 'artifacts.pkl', 'wb') as f:
        pickle.dump(artifacts, f)
    
    logger.info("Training complete!")
    logger.info(f"Models saved to {config.MODEL_SAVE_PATH}")
    logger.info(f"LSTM best validation loss: {lstm_history['best_val_loss']:.4f}")
    logger.info(f"Autoencoder best validation loss: {ae_history['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
