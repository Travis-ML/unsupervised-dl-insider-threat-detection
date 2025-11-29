"""
Unsupervised Deep Learning for Insider Threat Detection
Inference Script for Real-time Anomaly Detection

This script loads trained models and performs real-time anomaly detection
on streaming security log data.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import deque, defaultdict
from datetime import datetime, timedelta
import logging

# Import model classes from training script
from train_insider_threat_detection import (
    LSTMSequenceModel, 
    Autoencoder, 
    LogNormalizer,
    Config
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class InsiderThreatDetector:
    """Real-time insider threat detector using LSTM and Autoencoder models"""
    
    def __init__(self, model_path: str):
        """
        Initialize the detector with trained models
        
        Args:
            model_path: Path to directory containing trained models and artifacts
        """
        self.model_path = Path(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load artifacts
        logger.info(f"Loading models from {model_path}")
        with open(self.model_path / 'artifacts.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        
        self.normalizer = artifacts['normalizer']
        self.scaler = artifacts['scaler']
        self.vocab_sizes = artifacts['vocab_sizes']
        self.thresholds = artifacts['thresholds']
        self.config = artifacts['config']
        
        # Initialize models
        self.lstm_model = LSTMSequenceModel(self.config, self.vocab_sizes)
        self.lstm_model.load_state_dict(
            torch.load(self.model_path / 'lstm_best.pth', map_location=self.device)
        )
        self.lstm_model.to(self.device)
        self.lstm_model.eval()
        
        self.autoencoder_model = Autoencoder(
            self.scaler.n_features_in_, 
            self.config
        )
        self.autoencoder_model.load_state_dict(
            torch.load(self.model_path / 'autoencoder_best.pth', map_location=self.device)
        )
        self.autoencoder_model.to(self.device)
        self.autoencoder_model.eval()
        
        # Maintain state per user
        self.user_sequences = defaultdict(lambda: deque(maxlen=self.config.SEQUENCE_LENGTH))
        self.user_events = defaultdict(list)
        self.last_aggregation = {}
        
        logger.info(f"Models loaded successfully on {self.device}")
        logger.info(f"LSTM threshold: {self.thresholds['lstm_threshold']:.4f}")
        logger.info(f"Autoencoder threshold: {self.thresholds['autoencoder_threshold']:.4f}")
    
    def normalize_event(self, event: Dict) -> Dict:
        """Normalize a single log event"""
        # Convert to DataFrame for processing
        df = pd.DataFrame([event])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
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
        
        # Log transform
        df['data_volume_log'] = np.log1p(df['data_volume'])
        
        # Encode categorical features
        try:
            df['event_type_idx'] = self.normalizer.event_type_encoder.transform(df['event_type'])
        except ValueError:
            # Unknown event type, use 0 (or handle as needed)
            df['event_type_idx'] = 0
        
        try:
            df['user_idx'] = self.normalizer.user_encoder.transform(df['user_id'])
        except ValueError:
            df['user_idx'] = 0
        
        try:
            df['source_ip_idx'] = self.normalizer.source_ip_encoder.transform(df['source_ip'])
        except ValueError:
            df['source_ip_idx'] = 0
        
        try:
            df['dest_ip_idx'] = self.normalizer.dest_ip_encoder.transform(df['dest_ip'])
        except ValueError:
            df['dest_ip_idx'] = 0
        
        try:
            df['resource_idx'] = self.normalizer.resource_encoder.transform(df['resource'])
        except ValueError:
            df['resource_idx'] = 0
        
        df['success'] = df['result'].apply(lambda x: 1 if x == 'success' else 0)
        
        return df.iloc[0].to_dict()
    
    def extract_sequence_features(self, normalized_event: Dict) -> np.ndarray:
        """Extract feature vector for sequence model"""
        features = [
            normalized_event['event_type_idx'],
            normalized_event['source_ip_idx'],
            normalized_event['dest_ip_idx'],
            normalized_event['resource_idx'],
            normalized_event['data_volume_log'],
            normalized_event['hour'],
            normalized_event['day_of_week'],
            normalized_event['is_weekend'],
            normalized_event['is_night'],
            normalized_event['success']
        ]
        return np.array(features, dtype=np.float32)
    
    def check_sequence_anomaly(self, user_id: str) -> Optional[Dict]:
        """
        Check for sequence anomaly using LSTM model
        
        Returns:
            Dict with anomaly details if detected, None otherwise
        """
        if len(self.user_sequences[user_id]) < self.config.SEQUENCE_LENGTH:
            return None
        
        # Get sequence
        sequence = np.array(list(self.user_sequences[user_id]))
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        # Get the next event (last in sequence) as target
        target = sequence[-1]
        target_tensor = torch.FloatTensor(target).unsqueeze(0).to(self.device)
        
        # Compute anomaly score
        with torch.no_grad():
            anomaly_score = self.lstm_model.compute_anomaly_score(
                sequence_tensor[:, :-1, :],  # All but last event
                target_tensor
            ).item()
        
        # Check if anomalous
        if anomaly_score > self.thresholds['lstm_threshold']:
            return {
                'type': 'sequence_anomaly',
                'user_id': user_id,
                'score': anomaly_score,
                'threshold': self.thresholds['lstm_threshold'],
                'severity': 'high' if anomaly_score > 2 * self.thresholds['lstm_threshold'] else 'medium'
            }
        
        return None
    
    def aggregate_profile_features(self, events: List[Dict]) -> np.ndarray:
        """Aggregate events into profile features"""
        if len(events) == 0:
            return None
        
        df = pd.DataFrame(events)
        
        # Aggregate features
        features = {
            'num_events': len(df),
            'num_unique_event_types': df['event_type'].nunique(),
            'num_logons': (df['event_type'] == 'logon').sum(),
            'num_file_access': (df['event_type'] == 'file_access').sum(),
            'num_network_connections': (df['event_type'] == 'network_connection').sum(),
            'total_bytes': df['data_volume'].sum(),
            'max_bytes': df['data_volume'].max(),
            'mean_bytes': df['data_volume'].mean(),
            'num_unique_dest_ips': df['dest_ip'].nunique(),
            'num_unique_source_ips': df['source_ip'].nunique(),
            'num_unique_resources': df['resource'].nunique(),
            'success_rate': df['success'].mean() if 'success' in df else 0,
            'num_failures': (df['success'] == 0).sum() if 'success' in df else 0,
            'avg_hour': df['hour'].mean(),
            'std_hour': df['hour'].std(),
            'night_activity_ratio': df['is_night'].mean(),
            'weekend_activity_ratio': df['is_weekend'].mean(),
            'event_type_entropy': -sum(
                p * np.log(p) for p in df['event_type'].value_counts(normalize=True)
                if p > 0
            ) if len(df) > 0 else 0,
        }
        
        feature_vector = np.array(list(features.values()), dtype=np.float32)
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
        
        return feature_vector.reshape(1, -1)
    
    def check_profile_anomaly(self, user_id: str) -> Optional[Dict]:
        """
        Check for profile anomaly using Autoencoder model
        
        Returns:
            Dict with anomaly details if detected, None otherwise
        """
        # Get recent events for this user
        events = self.user_events[user_id]
        
        if len(events) < 5:  # Need minimum events to create profile
            return None
        
        # Aggregate features
        profile_features = self.aggregate_profile_features(events)
        if profile_features is None:
            return None
        
        # Standardize
        profile_features = self.scaler.transform(profile_features)
        profile_tensor = torch.FloatTensor(profile_features).to(self.device)
        
        # Compute anomaly score
        with torch.no_grad():
            anomaly_score = self.autoencoder_model.compute_anomaly_score(profile_tensor).item()
        
        # Check if anomalous
        if anomaly_score > self.thresholds['autoencoder_threshold']:
            return {
                'type': 'profile_anomaly',
                'user_id': user_id,
                'score': anomaly_score,
                'threshold': self.thresholds['autoencoder_threshold'],
                'num_events': len(events),
                'severity': 'high' if anomaly_score > 2 * self.thresholds['autoencoder_threshold'] else 'medium'
            }
        
        return None
    
    def process_event(self, event: Dict) -> List[Dict]:
        """
        Process a single log event and return any detected anomalies
        
        Args:
            event: Raw log event dict with fields like timestamp, user_id, event_type, etc.
        
        Returns:
            List of anomaly alerts (empty if no anomalies detected)
        """
        alerts = []
        
        # Normalize event
        normalized = self.normalize_event(event)
        user_id = normalized.get('user_id', 'unknown')
        
        # Extract features
        event_features = self.extract_sequence_features(normalized)
        
        # Update user sequence buffer
        self.user_sequences[user_id].append(event_features)
        
        # Update user events for profile aggregation
        self.user_events[user_id].append(event)
        
        # Keep only recent events (e.g., last hour)
        current_time = pd.to_datetime(event['timestamp'])
        cutoff_time = current_time - timedelta(hours=1)
        self.user_events[user_id] = [
            e for e in self.user_events[user_id]
            if pd.to_datetime(e['timestamp']) > cutoff_time
        ]
        
        # Check sequence anomaly
        seq_anomaly = self.check_sequence_anomaly(user_id)
        if seq_anomaly:
            seq_anomaly['timestamp'] = event['timestamp']
            seq_anomaly['event_type'] = event.get('event_type')
            alerts.append(seq_anomaly)
            logger.warning(f"Sequence anomaly detected for user {user_id}: score={seq_anomaly['score']:.4f}")
        
        # Check profile anomaly (every N events or every time window)
        if len(self.user_events[user_id]) % 10 == 0:  # Check every 10 events
            profile_anomaly = self.check_profile_anomaly(user_id)
            if profile_anomaly:
                profile_anomaly['timestamp'] = event['timestamp']
                alerts.append(profile_anomaly)
                logger.warning(f"Profile anomaly detected for user {user_id}: score={profile_anomaly['score']:.4f}")
        
        return alerts
    
    def process_batch(self, events: List[Dict]) -> List[Dict]:
        """
        Process a batch of events
        
        Args:
            events: List of raw log events
        
        Returns:
            List of all anomaly alerts
        """
        all_alerts = []
        
        for event in events:
            alerts = self.process_event(event)
            all_alerts.extend(alerts)
        
        return all_alerts


def demo_inference():
    """Demonstration of inference on sample events"""
    
    # Initialize detector
    detector = InsiderThreatDetector('models/')
    
    # Sample events (in real deployment, these would come from a stream)
    sample_events = [
        {
            'timestamp': '2025-11-29T14:30:00Z',
            'user_id': 'alice',
            'source_ip': '10.0.0.15',
            'dest_ip': '172.16.1.10',
            'event_type': 'network_connection',
            'result': 'success',
            'data_volume': 5120,
            'resource': 'server01'
        },
        {
            'timestamp': '2025-11-29T14:31:00Z',
            'user_id': 'alice',
            'source_ip': '10.0.0.15',
            'dest_ip': '172.16.1.11',
            'event_type': 'logon',
            'result': 'success',
            'data_volume': 0,
            'resource': 'DC01'
        },
        {
            'timestamp': '2025-11-29T02:15:00Z',  # Unusual time
            'user_id': 'bob',
            'source_ip': '192.168.1.50',
            'dest_ip': '10.0.0.100',
            'event_type': 'file_access',
            'result': 'success',
            'data_volume': 1048576,  # Large transfer
            'resource': 'sensitive_docs'
        }
    ]
    
    # Process events
    logger.info("Processing sample events...")
    alerts = detector.process_batch(sample_events)
    
    if alerts:
        logger.info(f"\nDetected {len(alerts)} anomalies:")
        for alert in alerts:
            logger.info(f"\n{json.dumps(alert, indent=2)}")
    else:
        logger.info("No anomalies detected in sample events")


def stream_inference(stream_source: str, output_path: str):
    """
    Real-time inference on streaming log data
    
    Args:
        stream_source: Path to streaming log file (JSONL format)
        output_path: Path to save alerts
    """
    detector = InsiderThreatDetector('models/')
    
    logger.info(f"Starting stream inference from {stream_source}")
    logger.info(f"Alerts will be saved to {output_path}")
    
    with open(output_path, 'w') as alert_file:
        with open(stream_source, 'r') as stream:
            for line_num, line in enumerate(stream, 1):
                try:
                    event = json.loads(line.strip())
                    alerts = detector.process_event(event)
                    
                    # Save alerts
                    for alert in alerts:
                        alert_file.write(json.dumps(alert) + '\n')
                        alert_file.flush()
                    
                    if line_num % 1000 == 0:
                        logger.info(f"Processed {line_num} events")
                
                except json.JSONDecodeError:
                    logger.error(f"Invalid JSON on line {line_num}")
                except Exception as e:
                    logger.error(f"Error processing line {line_num}: {e}")
    
    logger.info("Stream inference complete")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Insider Threat Detection Inference')
    parser.add_argument('--mode', choices=['demo', 'stream'], default='demo',
                       help='Inference mode')
    parser.add_argument('--stream-source', type=str,
                       help='Path to stream source file (for stream mode)')
    parser.add_argument('--output', type=str, default='alerts.jsonl',
                       help='Path to save alerts')
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        demo_inference()
    else:
        if not args.stream_source:
            parser.error("--stream-source required for stream mode")
        stream_inference(args.stream_source, args.output)
