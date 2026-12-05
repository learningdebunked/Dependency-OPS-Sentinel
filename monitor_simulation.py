#!/usr/bin/env python3
"""
Real-time monitoring script that generates mock data for the dashboard.
This is a standalone script that doesn't depend on the complex simulation.
"""

import asyncio
import aiohttp
import random
import json
from datetime import datetime, timezone
from typing import Dict, Any


class SimpleMonitor:
    """Simple monitoring system that generates realistic metrics."""
    
    def __init__(self, api_url="http://localhost:8000"):
        self.api_url = api_url
        self.services = [
            "api-gateway",
            "user-service",
            "product-service",
            "order-service",
            "payment-service",
            "inventory-service",
            "notification-service",
            "analytics-service",
            "search-service",
            "database",
            "cache"
        ]
        self.metrics = {service: self._init_metrics() for service in self.services}
        self.incident = None
        self.cycle = 0
        
    def _init_metrics(self) -> Dict[str, float]:
        """Initialize baseline metrics for a service."""
        return {
            "cpu_usage": random.uniform(20, 40),
            "memory_usage": random.uniform(30, 50),
            "latency": random.uniform(20, 100),
            "error_rate": random.uniform(0, 1)
        }
    
    def _update_metrics(self, service: str):
        """Update metrics with realistic variations."""
        metrics = self.metrics[service]
        
        # Normal variation
        metrics["cpu_usage"] += random.uniform(-5, 5)
        metrics["memory_usage"] += random.uniform(-3, 3)
        metrics["latency"] += random.uniform(-10, 10)
        metrics["error_rate"] += random.uniform(-0.5, 0.5)
        
        # Apply incident effects
        if self.incident and self.incident["service"] == service:
            incident_type = self.incident["type"]
            if incident_type == "cpu_spike":
                metrics["cpu_usage"] = random.uniform(85, 95)
            elif incident_type == "memory_leak":
                metrics["memory_usage"] += 2
            elif incident_type == "network_latency":
                metrics["latency"] = random.uniform(500, 2000)
            elif incident_type == "error_rate_increase":
                metrics["error_rate"] = random.uniform(15, 30)
        
        # Clamp values
        metrics["cpu_usage"] = max(10, min(100, metrics["cpu_usage"]))
        metrics["memory_usage"] = max(10, min(100, metrics["memory_usage"]))
        metrics["latency"] = max(10, min(3000, metrics["latency"]))
        metrics["error_rate"] = max(0, min(50, metrics["error_rate"]))
        
        return metrics
    
    def _check_incident(self):
        """Check if we should trigger or resolve an incident."""
        if self.incident:
            # Check if incident should resolve
            if self.cycle - self.incident["start_cycle"] > self.incident["duration_cycles"]:
                service = self.incident["service"]
                incident_type = self.incident["type"]
                self.incident = None
                return {"type": "log", "message": f"✅ RESOLVED: {incident_type} in {service}", "level": "success"}
        else:
            # 10% chance to trigger incident
            if random.random() < 0.1:
                incident_types = ["cpu_spike", "memory_leak", "network_latency", "error_rate_increase"]
                self.incident = {
                    "type": random.choice(incident_types),
                    "service": random.choice(self.services),
                    "start_cycle": self.cycle,
                    "duration_cycles": random.randint(30, 90)  # 1-3 minutes at 2s per cycle
                }
                return {
                    "type": "incident",
                    "incident": {
                        "type": self.incident["type"],
                        "service": self.incident["service"],
                        "duration": self.incident["duration_cycles"] * 2
                    }
                }
        return None
    
    async def broadcast(self, data: Dict[str, Any]):
        """Broadcast data to the dashboard."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_url}/broadcast",
                    json=data,
                    timeout=aiohttp.ClientTimeout(total=1)
                ) as response:
                    pass
        except Exception as e:
            pass  # Silently fail
    
    async def run(self, duration_minutes: int = 10):
        """Run the monitoring loop."""
        print(f"\n{'='*80}")
        print(f"🚀 DOS LIVE MONITORING")
        print(f"{'='*80}")
        print(f"Duration: {duration_minutes} minutes")
        print(f"Dashboard: {self.api_url}")
        print(f"Open dashboard.html in your browser")
        print(f"{'='*80}\n")
        
        # Check API connection
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.api_url}/health", timeout=aiohttp.ClientTimeout(total=2)) as response:
                    if response.status == 200:
                        print("✅ Connected to API server\n")
                    else:
                        print(f"⚠️  API server status: {response.status}\n")
        except:
            print("⚠️  Could not connect to API server")
            print("   Make sure to run: python -m uvicorn dos.api.app:app --reload\n")
            return
        
        end_cycle = duration_minutes * 30  # 30 cycles per minute (2s each)
        
        while self.cycle < end_cycle:
            self.cycle += 1
            timestamp = datetime.now(timezone.utc)
            
            # Update all service metrics
            all_metrics = {}
            for service in self.services:
                all_metrics[service] = self._update_metrics(service)
            
            # Broadcast metrics
            await self.broadcast({
                "type": "metrics",
                "timestamp": timestamp.isoformat(),
                "services": all_metrics,
                "cycle": self.cycle
            })
            
            # Check for incidents
            incident_event = self._check_incident()
            if incident_event:
                await self.broadcast(incident_event)
                if incident_event["type"] == "incident":
                    print(f"🚨 INCIDENT: {incident_event['incident']['type']} in {incident_event['incident']['service']}")
                elif incident_event["type"] == "log":
                    print(incident_event["message"])
            
            # Display status
            healthy = sum(1 for m in all_metrics.values() 
                         if m["cpu_usage"] < 70 and m["error_rate"] < 2)
            status = f"[Cycle {self.cycle}/{end_cycle}] {timestamp.strftime('%H:%M:%S')} | "
            if self.incident:
                remaining = (self.incident["duration_cycles"] - (self.cycle - self.incident["start_cycle"])) * 2
                status += f"🚨 {self.incident['type']} in {self.incident['service']} ({remaining}s left)"
            else:
                status += f"✅ {healthy}/{len(self.services)} services healthy"
            
            print(f"\r{status}", end="", flush=True)
            
            await asyncio.sleep(2)
        
        print(f"\n\n{'='*80}")
        print(f"✅ Monitoring completed!")
        print(f"{'='*80}\n")


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="DOS Live Monitoring")
    parser.add_argument("--duration", type=int, default=10, help="Duration in minutes")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000", help="API URL")
    
    args = parser.parse_args()
    
    monitor = SimpleMonitor(api_url=args.api_url)
    await monitor.run(duration_minutes=args.duration)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n🛑 Stopped by user\n")
