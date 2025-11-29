"""
Synthetic Security Log Data Generator

Generates realistic synthetic security logs for training and testing
the insider threat detection system.
"""

import json
import random
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict
import argparse


class SyntheticLogGenerator:
    """Generate synthetic security logs with normal and anomalous patterns"""
    
    def __init__(self, num_users: int = 50, num_days: int = 30, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        
        self.num_users = num_users
        self.num_days = num_days
        self.start_date = datetime(2025, 10, 1, 0, 0, 0)
        
        # Define event types
        self.event_types = [
            'logon', 'logoff', 'file_access', 'file_write', 'file_delete',
            'network_connection', 'process_execution', 'privilege_escalation',
            'usb_activity', 'email_send', 'database_query', 'api_call'
        ]
        
        # Define IP ranges
        self.internal_ips = self._generate_ip_pool('10.0.0.', 1, 255)
        self.server_ips = self._generate_ip_pool('172.16.1.', 1, 50)
        self.external_ips = self._generate_ip_pool('8.8.', 1, 100)
        
        # Generate users
        self.users = [f'user_{i:03d}' for i in range(num_users)]
        
        # Assign user profiles (most are normal, some are malicious)
        self.user_profiles = self._create_user_profiles()
        
        # Resources
        self.resources = [
            'DC01', 'FileServer01', 'WebServer01', 'Database01',
            'HR_docs', 'Finance_reports', 'Customer_data', 'Source_code',
            'Admin_tools', 'Backup_server'
        ]
        
    def _generate_ip_pool(self, prefix: str, start: int, count: int) -> List[str]:
        """Generate pool of IP addresses"""
        return [f'{prefix}{i}' for i in range(start, start + count)]
    
    def _create_user_profiles(self) -> Dict:
        """Create user behavior profiles"""
        profiles = {}
        
        for user in self.users:
            # Most users are normal
            is_malicious = random.random() < 0.05  # 5% malicious users
            
            # Work hours (8am-6pm for most users)
            if not is_malicious:
                work_start = random.randint(7, 9)
                work_end = random.randint(17, 19)
            else:
                # Malicious users may work odd hours
                work_start = random.randint(6, 10)
                work_end = random.randint(16, 23)
            
            profiles[user] = {
                'is_malicious': is_malicious,
                'work_hours': (work_start, work_end),
                'primary_ip': random.choice(self.internal_ips),
                'frequent_resources': random.sample(self.resources, k=random.randint(2, 5)),
                'activity_level': random.choice(['low', 'medium', 'high']),
                'department': random.choice(['Engineering', 'Finance', 'HR', 'Sales', 'IT'])
            }
        
        return profiles
    
    def _generate_timestamp(self, day: int, user: str, is_anomaly: bool = False) -> datetime:
        """Generate timestamp based on user profile"""
        profile = self.user_profiles[user]
        date = self.start_date + timedelta(days=day)
        
        if is_anomaly or profile['is_malicious']:
            # Anomalous activity at odd hours
            if random.random() < 0.3:
                hour = random.randint(0, 6)  # Late night
            else:
                hour = random.randint(profile['work_hours'][0], profile['work_hours'][1])
        else:
            # Normal work hours
            hour = random.randint(profile['work_hours'][0], profile['work_hours'][1])
        
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        
        return datetime(date.year, date.month, date.day, hour, minute, second)
    
    def _generate_normal_event(self, user: str, day: int) -> Dict:
        """Generate a normal event for a user"""
        profile = self.user_profiles[user]
        timestamp = self._generate_timestamp(day, user)
        
        # Event type based on typical user behavior
        event_type_weights = {
            'logon': 5,
            'logoff': 5,
            'file_access': 15,
            'file_write': 10,
            'network_connection': 20,
            'process_execution': 10,
            'email_send': 8,
            'database_query': 5,
            'api_call': 7,
            'file_delete': 2,
            'usb_activity': 1,
            'privilege_escalation': 1
        }
        
        event_type = random.choices(
            list(event_type_weights.keys()),
            weights=list(event_type_weights.values())
        )[0]
        
        # Source and destination IPs
        source_ip = profile['primary_ip']
        
        if event_type == 'network_connection':
            # Internal or server connection
            dest_ip = random.choice(self.server_ips + self.internal_ips)
        else:
            dest_ip = random.choice(self.server_ips)
        
        # Resource
        if random.random() < 0.7:
            resource = random.choice(profile['frequent_resources'])
        else:
            resource = random.choice(self.resources)
        
        # Data volume
        if event_type in ['file_access', 'file_write', 'network_connection']:
            data_volume = int(np.random.lognormal(10, 2))  # Log-normal distribution
        else:
            data_volume = 0
        
        # Success rate (most events succeed)
        result = 'success' if random.random() < 0.95 else 'failure'
        
        return {
            'timestamp': timestamp.isoformat() + 'Z',
            'user_id': user,
            'source_ip': source_ip,
            'dest_ip': dest_ip,
            'event_type': event_type,
            'resource': resource,
            'data_volume': data_volume,
            'result': result,
            'source': 'synthetic'
        }
    
    def _generate_anomalous_event(self, user: str, day: int, anomaly_type: str) -> Dict:
        """Generate an anomalous event"""
        profile = self.user_profiles[user]
        timestamp = self._generate_timestamp(day, user, is_anomaly=True)
        
        if anomaly_type == 'data_exfiltration':
            # Large data transfer at odd hours
            event_type = random.choice(['file_access', 'network_connection', 'usb_activity'])
            source_ip = profile['primary_ip']
            dest_ip = random.choice(self.external_ips)  # External IP
            resource = random.choice(['Customer_data', 'Finance_reports', 'Source_code'])
            data_volume = int(np.random.lognormal(15, 1))  # Very large transfer
            result = 'success'
        
        elif anomaly_type == 'lateral_movement':
            # Unusual logon to many different systems
            event_type = random.choice(['logon', 'network_connection'])
            source_ip = profile['primary_ip']
            dest_ip = random.choice(self.server_ips)
            resource = random.choice([r for r in self.resources if r not in profile['frequent_resources']])
            data_volume = 0
            result = 'success' if random.random() < 0.7 else 'failure'
        
        elif anomaly_type == 'privilege_escalation':
            # Unusual privilege escalation or admin activity
            event_type = random.choice(['privilege_escalation', 'process_execution'])
            source_ip = profile['primary_ip']
            dest_ip = random.choice(self.server_ips)
            resource = 'Admin_tools'
            data_volume = 0
            result = 'success'
        
        else:  # 'after_hours_activity'
            # Normal event but at unusual time (already handled by timestamp)
            return self._generate_normal_event(user, day)
        
        return {
            'timestamp': timestamp.isoformat() + 'Z',
            'user_id': user,
            'source_ip': source_ip,
            'dest_ip': dest_ip,
            'event_type': event_type,
            'resource': resource,
            'data_volume': data_volume,
            'result': result,
            'source': 'synthetic',
            'is_anomaly': True,
            'anomaly_type': anomaly_type
        }
    
    def generate_logs(self, events_per_day: int = 1000, anomaly_rate: float = 0.02) -> List[Dict]:
        """
        Generate synthetic security logs
        
        Args:
            events_per_day: Average number of events per day
            anomaly_rate: Fraction of events that are anomalous
        
        Returns:
            List of log events
        """
        logs = []
        
        for day in range(self.num_days):
            # Number of events for this day
            num_events = int(np.random.normal(events_per_day, events_per_day * 0.1))
            
            for _ in range(num_events):
                # Select random user
                user = random.choice(self.users)
                profile = self.user_profiles[user]
                
                # Decide if this is an anomaly
                is_anomaly = random.random() < anomaly_rate or profile['is_malicious']
                
                if is_anomaly:
                    anomaly_type = random.choice([
                        'data_exfiltration',
                        'lateral_movement',
                        'privilege_escalation',
                        'after_hours_activity'
                    ])
                    event = self._generate_anomalous_event(user, day, anomaly_type)
                else:
                    event = self._generate_normal_event(user, day)
                
                logs.append(event)
        
        # Sort by timestamp
        logs.sort(key=lambda x: x['timestamp'])
        
        return logs
    
    def save_logs(self, logs: List[Dict], output_path: str):
        """Save logs to JSONL file"""
        with open(output_path, 'w') as f:
            for log in logs:
                f.write(json.dumps(log) + '\n')
        
        print(f"Saved {len(logs)} log events to {output_path}")
        
        # Print statistics
        anomalies = [log for log in logs if log.get('is_anomaly', False)]
        print(f"Normal events: {len(logs) - len(anomalies)}")
        print(f"Anomalous events: {len(anomalies)}")
        print(f"Anomaly rate: {len(anomalies) / len(logs) * 100:.2f}%")
        
        if anomalies:
            print("\nAnomaly breakdown:")
            anomaly_types = {}
            for log in anomalies:
                atype = log.get('anomaly_type', 'unknown')
                anomaly_types[atype] = anomaly_types.get(atype, 0) + 1
            for atype, count in anomaly_types.items():
                print(f"  {atype}: {count}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic security logs')
    parser.add_argument('--output', type=str, default='normalized_logs.json',
                       help='Output file path')
    parser.add_argument('--num-users', type=int, default=50,
                       help='Number of users')
    parser.add_argument('--num-days', type=int, default=30,
                       help='Number of days to simulate')
    parser.add_argument('--events-per-day', type=int, default=1000,
                       help='Average events per day')
    parser.add_argument('--anomaly-rate', type=float, default=0.02,
                       help='Fraction of anomalous events (0.02 = 2%)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    print("Generating synthetic security logs...")
    print(f"Users: {args.num_users}")
    print(f"Days: {args.num_days}")
    print(f"Events per day: {args.events_per_day}")
    print(f"Anomaly rate: {args.anomaly_rate * 100:.1f}%")
    print()
    
    generator = SyntheticLogGenerator(
        num_users=args.num_users,
        num_days=args.num_days,
        seed=args.seed
    )
    
    logs = generator.generate_logs(
        events_per_day=args.events_per_day,
        anomaly_rate=args.anomaly_rate
    )
    
    generator.save_logs(logs, args.output)


if __name__ == '__main__':
    main()
