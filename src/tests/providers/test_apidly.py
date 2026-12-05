import logging

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt._internal.constraints import find_accelerators
from gpuhunt.providers.apidly import GPU_NAME_MAP, PRICES_URL, ApidlyProvider, make_offers

# Plans recorded from GET https://apidly.com/api/public/prices (2026-12-05), trimmed to the
# fields the provider reads. `vram_gb` is the total GPU memory of the plan.
RECORDED_PLANS = [
    {
        "id": "rtx-2080-ti-22gb-1x",
        "name": "1× RTX 2080 Ti 22GB",
        "gpu_model": "RTX 2080 Ti",
        "gpu_count": 1,
        "vram_gb": 22,
        "vcpus": 8,
        "ram_gb": 16,
        "disk_gb": 80,
        "price_per_hour_usd": 0.179,
        "interruptible_price_per_hour_usd": None,
        "storage_per_gb_hour_usd": 0.000708,
        "availability": "available",
    },
    {
        "id": "rtx-4090-1x",
        "name": "1× RTX 4090",
        "gpu_model": "RTX 4090",
        "gpu_count": 1,
        "vram_gb": 24,
        "vcpus": 8,
        "ram_gb": 24,
        "disk_gb": 60,
        "price_per_hour_usd": 0.88,
        "interruptible_price_per_hour_usd": 0.745,
        "storage_per_gb_hour_usd": 0.000708,
        "availability": "available",
    },
    {
        "id": "rtx-pro-6000-server-96gb-2x",
        "name": "2× RTX PRO 6000 Server 96GB",
        "gpu_model": "RTX PRO 6000 Server",
        "gpu_count": 2,
        "vram_gb": 192,
        "vcpus": 24,
        "ram_gb": 128,
        "disk_gb": 150,
        "price_per_hour_usd": 6.605,
        "interruptible_price_per_hour_usd": 5.34,
        "storage_per_gb_hour_usd": 0.000708,
        "availability": "available",
    },
    {
        "id": "h100-1x",
        "name": "1× H100",
        "gpu_model": "H100 SXM",
        "gpu_count": 1,
        "vram_gb": 80,
        "vcpus": 16,
        "ram_gb": 96,
        "disk_gb": 30,
        "price_per_hour_usd": 8.893,
        "interruptible_price_per_hour_usd": 4.34,
        "storage_per_gb_hour_usd": 0.000708,
        "availability": "limited",
    },
    {
        "id": "gtx-1070-8gb-1x",
        "name": "1× GTX 1070 8GB",
        "gpu_model": "GTX 1070",
        "gpu_count": 1,
        "vram_gb": 8,
        "vcpus": 2,
        "ram_gb": 4,
        "disk_gb": 60,
        "price_per_hour_usd": 0.094,
        "interruptible_price_per_hour_usd": 0.075,
        "storage_per_gb_hour_usd": 0.000708,
        "availability": "available",
    },
]


def _offer(name, price, cpu, memory, disk, count, gpu, gpu_memory, spot):
    return CatalogItem(
        provider="apidly",
        instance_name=name,
        location="any",
        price=price,
        cpu=cpu,
        memory=memory,
        disk_size=disk,
        gpu_vendor=AcceleratorVendor.NVIDIA,
        gpu_count=count,
        gpu_name=gpu,
        gpu_memory=gpu_memory,
        spot=spot,
    )


class TestGet:
    def test_recorded_feed(self, requests_mock, caplog):
        requests_mock.get(PRICES_URL, json={"provider": "Apidly", "plans": RECORDED_PLANS})

        with caplog.at_level(logging.WARNING):
            offers = ApidlyProvider.from_env().get()

        # Prices include the plan's default disk: compute + disk_gb * storage_per_gb_hour_usd.
        assert offers == [
            _offer("rtx-2080-ti-22gb-1x", 0.23564, 8, 16, 80, 1, "RTX2080Ti", 22, False),
            _offer("rtx-4090-1x", 0.78748, 8, 24, 60, 1, "RTX4090", 24, True),
            _offer("rtx-4090-1x", 0.92248, 8, 24, 60, 1, "RTX4090", 24, False),
            _offer("h100-1x", 4.36124, 16, 96, 30, 1, "H100", 80, True),
            _offer("rtx-pro-6000-server-96gb-2x", 5.4462, 24, 128, 150, 2, "RTXPRO6000", 96, True),
            _offer(
                "rtx-pro-6000-server-96gb-2x", 6.7112, 24, 128, 150, 2, "RTXPRO6000", 96, False
            ),
            _offer("h100-1x", 8.91424, 16, 96, 30, 1, "H100", 80, False),
        ]
        assert "unmapped gpu_model 'GTX 1070'" in caplog.text

    def test_empty_feed(self, requests_mock):
        requests_mock.get(PRICES_URL, json={"plans": []})

        assert ApidlyProvider().get() == []


class TestMakeOffers:
    def test_skips_unlaunchable_plans(self):
        plan = RECORDED_PLANS[1]
        plans = [
            {**plan, "availability": "sold_out"},
            {**plan, "availability": None},
            {**plan, "price_per_hour_usd": None},
            {**plan, "gpu_count": 0},
            {**plan, "vcpus": None},
            {**plan, "id": None},
        ]

        assert make_offers(plans) == []

    def test_missing_storage_price_means_compute_only(self):
        plan = {
            **RECORDED_PLANS[1],
            "storage_per_gb_hour_usd": None,
            "interruptible_price_per_hour_usd": None,
        }

        assert [(o.price, o.spot) for o in make_offers([plan])] == [(0.88, False)]


def test_gpu_name_map_uses_known_gpus():
    for apidly_name, gpu_name in GPU_NAME_MAP.items():
        assert find_accelerators(names=[gpu_name], vendors=[AcceleratorVendor.NVIDIA]), apidly_name
