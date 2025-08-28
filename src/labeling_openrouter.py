#!/usr/bin/env python3
"""
Label generator using OpenRouter for connected Telegram group pairs.
Input: CSV with peer_name_src, about_src, peer_name_dst, about_dst
Output: SQLite DB with shared-topic labels
"""

import os
import time
import logging
import sqlite3
import pandas as pd
import requests
from dotenv import load_dotenv

class BatchLabelerOpenRouter:
    def __init__(self, api_key: str, input_path: str, db_path: str = "link_labels.db", batch_size: int = 10, sleep_time: float = 2):
        self.api_key = api_key
        self.model = "meta-llama/llama-3.3-70b-instruct"
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.input_path = input_path
        self.db_path = db_path
        self.batch_size = batch_size
        self.sleep_time = sleep_time

        self._setup_logger()
        self._init_db()
        self._check_api()

    def _setup_logger(self):
        logging.basicConfig(
            filename="labeling_edge.log",
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )
        self.logger = logging.getLogger("BatchLabelerOpenRouter")

    def _init_db(self):
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS link_labels (
                rank INTEGER PRIMARY KEY,
                source_name TEXT,
                source_about TEXT,
                target_name TEXT,
                target_about TEXT,
                label TEXT
            )
        """)
        self.conn.commit()

    def _check_api(self):
        try:
            r = requests.get("https://openrouter.ai/api/v1/models", headers={"Authorization": f"Bearer {self.api_key}"})
            r.raise_for_status()
            print("✅ Successfully connected to OpenRouter API.")
            self.logger.info("Connected to OpenRouter API.")
        except Exception as e:
            print(f"❌ Failed to connect to OpenRouter API: {e}")
            self.logger.error(f"API connection failed: {e}")
            raise

    def get_topic_label(self, name_src: str, about_src: str, name_dst: str, about_dst: str) -> str:
        prompt = f"""دو گروه در تلگرام داریم که با هم ارتباط دارند:

➊ نام گروه اول: {name_src}
توضیحات گروه اول: {about_src}

➋ نام گروه دوم: {name_dst}
توضیحات گروه دوم: {about_dst}

این گروه در چه زمینه هست؟ فقط و فقط یک کلمه به عنوان لیبل فارسی بده (مثلاً: پزشکی، بدنسازی، خبری، آشپزی، گپ دوستانه، تفریحی و...)."""

        try:
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 30
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            self.logger.error(f"❌ API Error for {name_src} → {name_dst}: {e}")
            return f"ERROR: {e}"

    def already_labeled(self, rank: int) -> bool:
        self.cursor.execute("SELECT 1 FROM link_labels WHERE rank = ?", (rank,))
        return self.cursor.fetchone() is not None

    def run(self):
        df = pd.read_csv(self.input_path)
        total = len(df)
        self.logger.info(f"Started labeling {total} group pairs")

        batch = []

        for idx, row in df.iterrows():
            edge_id = int(row["rank"])
            if self.already_labeled(edge_id):
                continue

            label = self.get_topic_label(
                row["peer_name_src"], row["about_src"],
                row["peer_name_dst"], row["about_dst"]
            )

            batch.append((
                edge_id,
                row["peer_name_src"],
                row["about_src"],
                row["peer_name_dst"],
                row["about_dst"],
                label
            ))

            if len(batch) >= self.batch_size:
                self._save_batch(batch)
                self.logger.info(f"✅ Batch saved up to index {idx}")
                batch = []
                time.sleep(self.sleep_time)

        if batch:
            self._save_batch(batch)
            self.logger.info("✅ Final batch saved.")

        self.conn.close()
        self.logger.info("🎉 Labeling operation completed.")

    def _save_batch(self, batch_data):
        self.cursor.executemany(
            """
            INSERT OR REPLACE INTO link_labels 
            (rank, source_name, source_about, target_name, target_about, label) 
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            batch_data
        )
        self.conn.commit()


if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")  # Set this in your .env file
    print("🔐 Using API Key:", "Yes" if api_key else "Missing!")

    labeler = BatchLabelerOpenRouter(
        api_key=api_key,
        input_path="results/top1000_heaviest_edges_enriched.csv",  
        db_path="results/top1000_heaviest_edges_enriched_label.db",
        batch_size=50,
        sleep_time=2
    )
    labeler.run()
