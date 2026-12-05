import logging
import os

import requests

from gpuhunt._internal.models import AcceleratorVendor, CatalogItem, QueryFilter
from gpuhunt.providers.base import OnlineProvider

logger = logging.getLogger(__name__)

# Public price feed, no credentials required.
# Docs: https://apidly.com/docs
PRICES_URL = "https://apidly.com/api/public/prices"
TIMEOUT = 30
# Apidly plans are not pinned to a region: a server is placed on matching hardware at launch.
LOCATION = "any"
# Plans with other availability values (e.g. sold out) cannot be launched.
LAUNCHABLE_AVAILABILITY = ("available", "limited")

# Explicit mapping from Apidly `gpu_model` values to gpuhunt GPU names. Unmapped models are
# skipped with a warning, so a new model in the feed is never normalized incorrectly.
GPU_NAME_MAP = {
    "A10": "A10",
    "A40": "A40",
    "A100 PCIe": "A100",
    "A100 SXM4": "A100",
    "B200": "B200",
    "B300": "B300",
    "H100 NVL": "H100NVL",
    "H100 SXM": "H100",
    "H200": "H200",
    "H200 NVL": "H200NVL",
    "L4": "L4",
    "L40": "L40",
    "L40S": "L40S",
    "Quadro RTX 6000": "RTX6000",
    "RTX 2060": "RTX2060",
    "RTX 2060 SUPER": "RTX2060SUPER",
    "RTX 2070 SUPER": "RTX2070SUPER",
    "RTX 2080 Ti": "RTX2080Ti",
    "RTX 3050": "RTX3050",
    "RTX 3060": "RTX3060",
    "RTX 3060 Ti": "RTX3060Ti",
    "RTX 3070": "RTX3070",
    "RTX 3070 Ti": "RTX3070Ti",
    "RTX 3080": "RTX3080",
    "RTX 3080 Ti": "RTX3080Ti",
    "RTX 3090": "RTX3090",
    "RTX 3090 Ti": "RTX3090Ti",
    "RTX 4060": "RTX4060",
    "RTX 4060 Ti": "RTX4060Ti",
    "RTX 4070": "RTX4070",
    "RTX 4070 SUPER": "RTX4070SUPER",
    "RTX 4070 Ti": "RTX4070Ti",
    "RTX 4070 Ti SUPER": "RTX4070TiSUPER",
    "RTX 4080": "RTX4080",
    "RTX 4080 SUPER": "RTX4080SUPER",
    "RTX 4090": "RTX4090",
    "RTX 4500 Ada": "RTX4500Ada",
    "RTX 5000 Ada": "RTX5000Ada",
    "RTX 5060": "RTX5060",
    "RTX 5060 Ti": "RTX5060Ti",
    "RTX 5070": "RTX5070",
    "RTX 5070 Ti": "RTX5070Ti",
    "RTX 5080": "RTX5080",
    "RTX 5090": "RTX5090",
    "RTX 6000 Ada": "RTX6000Ada",
    "RTX A4000": "A4000",
    "RTX A4500": "A4500",
    "RTX A5000": "A5000",
    "RTX A6000": "A6000",
    "RTX PRO 4000": "RTXPRO4000",
    "RTX PRO 4500": "RTXPRO4500",
    "RTX PRO 5000": "RTXPRO5000",
    "RTX PRO 6000 Max-Q": "RTXPRO6000",
    "RTX PRO 6000 Server": "RTXPRO6000",
    "RTX PRO 6000 Workstation": "RTXPRO6000",
    "Tesla P100": "P100",
    "Tesla T4": "T4",
    "Tesla V100": "V100",
}


class ApidlyProvider(OnlineProvider):
    """
    Apidly (https://apidly.com) managed GPU servers billed per second.

    Offers come from the public price feed. Each plan is a fixed server configuration;
    `instance_name` is the plan id accepted by the Apidly API when launching a server.
    """

    NAME = "apidly"

    def __init__(self, prices_url: str = PRICES_URL):
        self.prices_url = prices_url

    @classmethod
    def from_env(cls) -> "ApidlyProvider":
        return cls(prices_url=os.getenv("APIDLY_PRICES_URL", PRICES_URL))

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        response = requests.get(self.prices_url, timeout=TIMEOUT)
        response.raise_for_status()
        offers = make_offers(response.json().get("plans") or [])
        return sorted(offers, key=lambda i: i.price)


def make_offers(plans: list[dict]) -> list[CatalogItem]:
    offers: list[CatalogItem] = []
    for plan in plans:
        offers.extend(_make_plan_offers(plan))
    return offers


def _make_plan_offers(plan: dict) -> list[CatalogItem]:
    plan_id = plan.get("id")
    if not plan_id:
        return []
    if plan.get("availability") not in LAUNCHABLE_AVAILABILITY:
        return []

    gpu_model = plan.get("gpu_model")
    gpu_name = GPU_NAME_MAP.get(gpu_model)
    if gpu_name is None:
        logger.warning("Skipping Apidly plan %s with unmapped gpu_model %r", plan_id, gpu_model)
        return []

    gpu_count = _as_int(plan.get("gpu_count"))
    total_vram = _as_float(plan.get("vram_gb"))
    cpu = _as_int(plan.get("vcpus"))
    memory = _as_float(plan.get("ram_gb"))
    disk_size = _as_float(plan.get("disk_gb"))
    price = _as_float(plan.get("price_per_hour_usd"))
    if not gpu_count or not total_vram or not cpu or not memory or not price:
        logger.warning("Skipping Apidly plan %s with incomplete specs or price", plan_id)
        return []

    # Compute and disk are billed separately. The offer price includes the plan's default
    # disk, so it matches what a running server with that disk costs per hour.
    storage_price = (_as_float(plan.get("storage_per_gb_hour_usd")) or 0.0) * (disk_size or 0.0)

    prices = [(price, False)]
    spot_price = _as_float(plan.get("interruptible_price_per_hour_usd"))
    if spot_price:
        prices.append((spot_price, True))

    return [
        CatalogItem(
            provider=ApidlyProvider.NAME,
            instance_name=plan_id,
            location=LOCATION,
            price=round(compute_price + storage_price, 5),
            cpu=cpu,
            memory=memory,
            gpu_vendor=AcceleratorVendor.NVIDIA,
            gpu_count=gpu_count,
            gpu_name=gpu_name,
            # The feed reports the total GPU memory of the plan.
            gpu_memory=round(total_vram / gpu_count, 2),
            spot=spot,
            disk_size=disk_size,
        )
        for compute_price, spot in prices
    ]


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str) or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str) or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None
