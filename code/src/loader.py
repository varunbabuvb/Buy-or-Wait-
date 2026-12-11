from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.schemas import RequestContext


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN values with empty strings or None-friendly Python types."""
    return df.fillna("")


class DatasetLoader:
    """Read-only loader for all CSV and media inputs under dataset/."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        self.requests_df = _clean_df(pd.read_csv(self.dataset_dir / "requests.csv", dtype=str))
        self.sample_requests_df = _clean_df(
            pd.read_csv(self.dataset_dir / "sample_requests.csv", dtype=str)
        )
        self.profiles_df = _clean_df(
            pd.read_csv(self.dataset_dir / "financial_profiles.csv", dtype=str)
        )
        self.events_df = _clean_df(
            pd.read_csv(self.dataset_dir / "financial_events.csv", dtype=str)
        )
        self.payment_options_df = _clean_df(
            pd.read_csv(self.dataset_dir / "request_payment_options.csv", dtype=str)
        )
        self.exchange_rates_df = _clean_df(
            pd.read_csv(self.dataset_dir / "exchange_rates.csv", dtype=str)
        )
        self.messages_df = _clean_df(pd.read_csv(self.dataset_dir / "messages.csv", dtype=str))
        self.images_df = _clean_df(pd.read_csv(self.dataset_dir / "images.csv", dtype=str))
        self.media_images_dir = self.dataset_dir / "media" / "images"

    def list_requests(self, use_samples: bool = False) -> list[dict]:
        df = self.sample_requests_df if use_samples else self.requests_df
        return df.to_dict(orient="records")

    def get_request_context(
        self,
        request_id: str,
        use_samples: bool = False,
    ) -> RequestContext:
        df = self.sample_requests_df if use_samples else self.requests_df
        req_rows = df[df["request_id"] == request_id]
        if req_rows.empty:
            raise KeyError(f"Request {request_id!r} not found (use_samples={use_samples})")
        req = req_rows.iloc[0].to_dict()
        user_id = req["user_id"]

        prof_rows = self.profiles_df[self.profiles_df["user_id"] == user_id]
        if prof_rows.empty:
            raise KeyError(f"Profile for user {user_id!r} not found")
        profile = prof_rows.iloc[0].to_dict()

        events_df = self.events_df[self.events_df["user_id"] == user_id].sort_values(
            by=["event_date", "event_id"]
        )
        events = events_df.to_dict(orient="records")

        opts_df = self.payment_options_df[
            self.payment_options_df["request_id"] == request_id
        ].sort_values(by=["payment_option_id"])
        payment_options = opts_df.to_dict(orient="records")

        # Include messages for this user that apply globally (blank request_id) or to this request.
        msgs_df = self.messages_df[
            (self.messages_df["user_id"] == user_id)
            & ((self.messages_df["request_id"] == "") | (self.messages_df["request_id"] == request_id))
        ].sort_values(by=["sent_at", "message_id"])
        messages = msgs_df.to_dict(orient="records")

        # Include images for this user that apply globally (blank request_id) or to this request.
        imgs_df = self.images_df[
            (self.images_df["user_id"] == user_id)
            & ((self.images_df["request_id"] == "") | (self.images_df["request_id"] == request_id))
        ].sort_values(by=["image_id"])
        images: list[dict] = []
        for row in imgs_df.to_dict(orient="records"):
            img_path = self.media_images_dir / f"{row['image_id']}.png"
            row["image_path"] = str(img_path)
            row["exists"] = img_path.exists()
            images.append(row)

        exchange_rates = self.exchange_rates_df.to_dict(orient="records")

        return RequestContext(
            request=req,
            profile=profile,
            events=events,
            payment_options=payment_options,
            exchange_rates=exchange_rates,
            messages=messages,
            images=images,
        )

    def get_blank_amount_events(self, user_id: Optional[str] = None) -> list[dict]:
        """Return events with blank amount (must be resolved via images.csv)."""
        df = self.events_df[self.events_df["amount"] == ""]
        if user_id is not None:
            df = df[df["user_id"] == user_id]
        return df.to_dict(orient="records")
