import datetime
import random
import sys
import warnings
from pathlib import Path

import opera_utils
import pytest
from dolphin.stack import CompressedSlcPlan

from disp_s1 import main, pge_runconfig
from disp_s1._log import InputValidationError
from disp_s1.main import (
    _assert_forward_mode_compressed,
    _assert_no_large_temporal_gaps,
)
from disp_s1.pge_runconfig import (
    AlgorithmParameters,
    DynamicAncillaryFileGroup,
    InputFileGroup,
    PrimaryExecutable,
    ProductPathGroup,
    RunConfig,
    StaticAncillaryFileGroup,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*utcnow.*:DeprecationWarning",
)


def test_algorithm_parameters_schema():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        AlgorithmParameters.print_yaml_schema()


def test_run_config_schema():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        RunConfig.print_yaml_schema()


@pytest.fixture
def input_file_group(slc_file_list_nc_with_sds):
    file_list, subdataset = slc_file_list_nc_with_sds
    return InputFileGroup(cslc_file_list=file_list, frame_id=11114)


@pytest.fixture
def algorithm_parameters_file(tmp_path):
    f = tmp_path / "test.yaml"
    # Produce all defaults
    AlgorithmParameters().to_yaml(f)
    return f


@pytest.fixture
def dynamic_ancillary_file_group(algorithm_parameters_file):
    return DynamicAncillaryFileGroup(
        algorithm_parameters_file=algorithm_parameters_file
    )


@pytest.fixture
def frame_to_burst_json_file():
    return opera_utils.datasets.fetch_frame_to_burst_mapping_file()


@pytest.fixture
def reference_date_json_file():
    return Path(__file__).parent / "data/reference-dates.json"


@pytest.fixture
def static_ancillary_file_group(frame_to_burst_json_file, reference_date_json_file):
    return StaticAncillaryFileGroup(
        frame_to_burst_json=frame_to_burst_json_file,
        reference_date_database_json=reference_date_json_file,
    )


@pytest.fixture
def product_path_group(tmp_path):
    product_path = tmp_path / "product_path"
    product_path.mkdir()
    return ProductPathGroup(product_path=product_path)


@pytest.fixture
def runconfig_minimum(
    input_file_group,
    dynamic_ancillary_file_group,
    static_ancillary_file_group,
    product_path_group,
):
    c = RunConfig(
        input_file_group=input_file_group,
        primary_executable=PrimaryExecutable(product_type="DISP_S1_HISTORICAL"),
        dynamic_ancillary_file_group=dynamic_ancillary_file_group,
        static_ancillary_file_group=static_ancillary_file_group,
        product_path_group=product_path_group,
    )
    assert c.static_ancillary_file_group.algorithm_parameters_overrides_json is None
    return c


def test_algorithm_parameters_defaults():
    """Test that AlgorithmParameters has the expected default values."""
    from dolphin.workflows import (
        InterferogramNetwork,
        OutputOptions,
        PhaseLinkingOptions,
        PsOptions,
        TimeseriesOptions,
        UnwrapOptions,
    )

    params = AlgorithmParameters()

    # Check direct attributes
    assert params.recommended_temporal_coherence_threshold == 0.6
    assert params.recommended_similarity_threshold == 0.4
    assert params.spatial_wavelength_cutoff == 30_000
    assert params.browse_image_vmin_vmax == (-0.05, 0.05)
    assert params.num_parallel_products == 4

    # Check that nested objects are created with their default factories
    assert isinstance(params.ps_options, PsOptions)
    assert isinstance(params.phase_linking, PhaseLinkingOptions)
    assert isinstance(params.interferogram_network, InterferogramNetwork)
    assert isinstance(params.unwrap_options, UnwrapOptions)
    assert isinstance(params.timeseries_options, TimeseriesOptions)
    assert isinstance(params.output_options, OutputOptions)


def test_runconfig_to_yaml(runconfig_minimum):
    print(runconfig_minimum.to_yaml(sys.stdout))


def test_runconfig_to_workflow(runconfig_minimum):
    w = runconfig_minimum.to_workflow()
    print(w)
    assert w.input_options.subdataset == "/data/VV"


def test_runconfig_from_workflow(
    tmp_path, frame_to_burst_json_file, reference_date_json_file, runconfig_minimum
):
    w = runconfig_minimum.to_workflow()
    frame_id = runconfig_minimum.input_file_group.frame_id
    algo_file = tmp_path / "algo_params.yaml"
    proc_mode = "historical"
    w2 = RunConfig.from_workflow(
        w,
        frame_id=frame_id,
        frame_to_burst_json=frame_to_burst_json_file,
        reference_date_json=reference_date_json_file,
        processing_mode=proc_mode,
        algorithm_parameters_file=algo_file,
    ).to_workflow()

    assert w == w2


def test_runconfig_yaml_roundtrip(tmp_path, runconfig_minimum):
    f = tmp_path / "test.yaml"
    runconfig_minimum.to_yaml(f)
    c = RunConfig.from_yaml(f)
    assert c == runconfig_minimum


@pytest.fixture
def hawaii_slc_list():
    # "23210": [
    #   "2016-07-08T16:15:44",
    #   "2017-07-09T16:15:07",
    #   "2018-07-16T16:15:14",
    #   "2019-07-11T16:15:20",
    #   "2020-07-17T16:15:27",
    #   "2021-07-12T16:15:32",
    #   "2022-07-13T16:16:21",
    #   "2023-07-08T16:16:25",
    #   "2024-07-14T16:16:24"
    # ],
    return [
        "COMPRESSED_OPERA_L2_CSLC-S1_T087-185680-IW1_20170610T000000Z_20170610T000000Z_20171001T000000Z_20240429T000000Z_S1B_VV_v1.1.h5",
        # This is the compressed SLC where the "base phase" date within a later
        # reference date. So we expected output index of 1:
        "COMPRESSED_OPERA_L2_CSLC-S1_T087-185680-IW1_20170709T000000Z_20170709T000000Z_20171201T000000Z_20240429T000000Z_S1B_VV_v1.1.h5",
        "COMPRESSED_OPERA_L2_CSLC-S1_T087-185680-IW1_20170709T000000Z_20171210T000000Z_20180604T000000Z_20240429T000000Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180610T161531Z_20240429T233903Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180622T161532Z_20240430T025857Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180628T161614Z_20240430T043443Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180710T161615Z_20240428T043529Z_S1A_VV_v1.1.h5",
        # This one should become the "extra reference":
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180716T161534Z_20240428T062045Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180722T161616Z_20240428T075037Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180728T161534Z_20240428T093746Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180803T161616Z_20240428T110636Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180809T161535Z_20240428T125546Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180815T161617Z_20240428T143339Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180827T161618Z_20240428T175537Z_S1A_VV_v1.1.h5",
    ]


def test_reference_changeover(
    dynamic_ancillary_file_group,
    static_ancillary_file_group,
    product_path_group,
    hawaii_slc_list,
):
    rc = RunConfig(
        input_file_group=InputFileGroup(cslc_file_list=hawaii_slc_list, frame_id=23210),
        primary_executable=PrimaryExecutable(product_type="DISP_S1_HISTORICAL"),
        dynamic_ancillary_file_group=dynamic_ancillary_file_group,
        static_ancillary_file_group=static_ancillary_file_group,
        product_path_group=product_path_group,
    )
    cfg = rc.to_workflow()
    assert cfg.output_options.extra_reference_date == datetime.datetime(2018, 7, 16)
    assert cfg.phase_linking.output_reference_idx == 1

    # Check a that non-exact match to the reference still works,
    # AFTER the reference request
    hawaii_slc_list[7] = (
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180717T161534Z_"
        "20240428T062045Z_S1B_VV_v1.1.h5"
    )
    rc = RunConfig(
        input_file_group=InputFileGroup(cslc_file_list=hawaii_slc_list, frame_id=23210),
        primary_executable=PrimaryExecutable(product_type="DISP_S1_HISTORICAL"),
        dynamic_ancillary_file_group=dynamic_ancillary_file_group,
        static_ancillary_file_group=static_ancillary_file_group,
        product_path_group=product_path_group,
    )
    cfg = rc.to_workflow()
    assert cfg.output_options.extra_reference_date == datetime.datetime(2018, 7, 17)

    # ...but not BEFORE the reference request
    hawaii_slc_list[7] = (
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20180715T161534Z_"
        "20240428T062045Z_S1B_VV_v1.1.h5"
    )
    rc = RunConfig(
        input_file_group=InputFileGroup(cslc_file_list=hawaii_slc_list, frame_id=23210),
        primary_executable=PrimaryExecutable(product_type="DISP_S1_HISTORICAL"),
        dynamic_ancillary_file_group=dynamic_ancillary_file_group,
        static_ancillary_file_group=static_ancillary_file_group,
        product_path_group=product_path_group,
    )
    cfg = rc.to_workflow()
    assert cfg.output_options.extra_reference_date == datetime.datetime(2018, 7, 22)


def _make_frame_files(
    sensing_time_list: list[datetime.datetime], num_compressed: int
) -> list[str]:
    comp_slcs = [
        # Note the fake (start, end) datetimes since we dont use those for these testes
        f"COMPRESSED_OPERA_T042-088905-{swath}_{d.strftime('%Y%m%dT%H%M%S')}_20200101_20210101.h5"
        for d in sensing_time_list[:num_compressed]
        for swath in ["IW1", "IW2", "IW3"]
    ]
    real_slcs = [
        f"OPERA_T042-088905-{swath}_{d.strftime('%Y%m%dT%H%M%S')}.h5"
        for d in sensing_time_list[num_compressed:]
        for swath in ["IW1", "IW2", "IW3"]
    ]
    return comp_slcs + real_slcs


def test_reference_date_computation():
    # Test from a sample alaska frame after dropping winter
    # it spans multiple years
    sensing_time_list = [
        datetime.datetime(2018, 8, 8, 16, 12, 51),
        datetime.datetime(2018, 8, 20, 16, 12, 51),
        datetime.datetime(2018, 9, 1, 16, 12, 52),
        datetime.datetime(2018, 9, 25, 16, 12, 53),
        datetime.datetime(2019, 8, 15, 16, 12, 57),
        datetime.datetime(2019, 8, 27, 16, 12, 58),
        datetime.datetime(2019, 9, 8, 16, 12, 58),
        datetime.datetime(2019, 9, 20, 16, 12, 59),
        datetime.datetime(2020, 6, 10, 16, 13),
        datetime.datetime(2020, 6, 22, 16, 13, 1),
        datetime.datetime(2020, 7, 4, 16, 13, 1),
        datetime.datetime(2020, 7, 16, 16, 13, 2),
        datetime.datetime(2020, 8, 9, 16, 13, 3),
        datetime.datetime(2020, 8, 21, 16, 13, 4),
        datetime.datetime(2020, 9, 2, 16, 13, 5),
    ]
    cslc_file_list = _make_frame_files(sensing_time_list, 0)
    random.shuffle(cslc_file_list)

    # Assume we nominally will reset the reference each august
    reference_datetimes = [datetime.datetime(y, 8, 1) for y in range(2018, 2025)]

    # We expect that
    # - The "output index" should be 0, since there's no compressed SLCs
    # - the "extra reference date" will be the *latest* one from the reference list
    # this is be 2020-08-09
    output_reference_idx, extra_reference_date = pge_runconfig._compute_reference_dates(
        reference_datetimes,
        cslc_file_list,
        compressed_slc_plan=CompressedSlcPlan.ALWAYS_FIRST,
    )
    assert output_reference_idx == 0
    assert extra_reference_date == datetime.date(2020, 8, 9)


def test_reference_first_in_stack():
    sensing_time_list = [
        datetime.datetime(2016, 8, 10, 0, 0),
        datetime.datetime(2016, 9, 3, 0, 0),
        datetime.datetime(2016, 9, 27, 0, 0),
        datetime.datetime(2016, 10, 21, 0, 0),
        datetime.datetime(2016, 11, 14, 0, 0),
        datetime.datetime(2016, 12, 8, 0, 0),
        datetime.datetime(2017, 1, 1, 0, 0),
        datetime.datetime(2017, 1, 13, 0, 0),
        datetime.datetime(2017, 1, 19, 0, 0),
        datetime.datetime(2017, 1, 25, 0, 0),
        datetime.datetime(2017, 2, 18, 0, 0),
        datetime.datetime(2017, 3, 2, 0, 0),
        datetime.datetime(2017, 3, 14, 0, 0),
        datetime.datetime(2017, 3, 26, 0, 0),
        datetime.datetime(2017, 4, 7, 0, 0),
    ]
    cslc_file_list = _make_frame_files(sensing_time_list, 0)
    random.shuffle(cslc_file_list)

    # Assume we nominally will reset the reference each august
    reference_datetimes = [datetime.datetime(y, 8, 1) for y in range(2018, 2025)]
    #   "11114": [
    reference_datetimes = [
        datetime.datetime.fromisoformat(s)
        for s in [
            "2016-08-10T14:07:13",
            "2017-08-17T14:07:19",
            "2018-08-12T14:07:25",
            "2019-08-13T14:06:50",
            "2020-08-13T14:07:38",
            "2021-08-14T14:07:02",
            "2022-08-15T14:07:50",
            "2023-08-10T14:07:54",
            "2024-08-16T14:07:51",
        ]
    ]

    # We expect that
    # - The "output index" should be 0: this is the first ministack
    # - the "extra reference date" will be the None
    output_reference_idx, extra_reference_date = pge_runconfig._compute_reference_dates(
        reference_datetimes,
        cslc_file_list,
        compressed_slc_plan=CompressedSlcPlan.ALWAYS_FIRST,
    )
    assert output_reference_idx == 0
    assert extra_reference_date is None


def test_repeated_compressed_dates():
    cslc_file_list = [
        "compressed_t087_185680_iw1_20180722_20190412_20190705.h5",
        "compressed_t087_185680_iw1_20190711_20190711_20191003.h5",
        "compressed_t087_185680_iw1_20190711_20191009_20200107.h5",
        "compressed_t087_185680_iw1_20190711_20200113_20200406.h5",
        "compressed_t087_185680_iw1_20200717_20200412_20200729.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200804T161629Z_20240501T010610Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200810T161548Z_20240501T030849Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200816T161630Z_20240501T042747Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200822T161548Z_20240501T062744Z_S1B_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200828T161631Z_20240501T075057Z_S1A_VV_v1.1.h5",
        "OPERA_L2_CSLC-S1_T087-185680-IW1_20200903T161549Z_20240501T094950Z_S1B_VV_v1.1.h5",
    ]
    random.shuffle(cslc_file_list)

    reference_datetimes = [
        datetime.datetime(2017, 7, 9),
        datetime.datetime(2018, 7, 16),
        datetime.datetime(2019, 7, 11),
        datetime.datetime(2020, 7, 17),
        datetime.datetime(2021, 7, 12),
    ]

    output_reference_idx, extra_reference_date = pge_runconfig._compute_reference_dates(
        reference_datetimes,
        cslc_file_list,
        compressed_slc_plan=CompressedSlcPlan.ALWAYS_FIRST,
    )
    # Should be the latest one: the compressed slc with 20200717
    assert output_reference_idx == 4
    assert extra_reference_date is None


def test_reference_date_last_per_ministack():
    compressed_slc_plan = CompressedSlcPlan.LAST_PER_MINISTACK
    sensing_time_list = [
        datetime.datetime(2016, 8, 10, 0, 0),
        datetime.datetime(2016, 9, 3, 0, 0),
        datetime.datetime(2016, 9, 27, 0, 0),
        datetime.datetime(2016, 10, 21, 0, 0),
        datetime.datetime(2016, 11, 14, 0, 0),
        datetime.datetime(2016, 12, 8, 0, 0),
        datetime.datetime(2017, 1, 1, 0, 0),
        datetime.datetime(2017, 1, 13, 0, 0),
        datetime.datetime(2017, 1, 19, 0, 0),
        datetime.datetime(2017, 1, 25, 0, 0),
        datetime.datetime(2017, 2, 18, 0, 0),
        datetime.datetime(2017, 3, 2, 0, 0),
        datetime.datetime(2017, 3, 14, 0, 0),
        datetime.datetime(2017, 3, 26, 0, 0),
        datetime.datetime(2017, 4, 7, 0, 0),
    ]
    cslc_file_list = _make_frame_files(
        sensing_time_list=sensing_time_list, num_compressed=0
    )
    random.shuffle(cslc_file_list)

    # Assume we nominally will reset the reference each august
    reference_datetimes = []
    # We expect that
    # - The "output index" should be 0: this is the first ministack
    # - the "extra reference date" will be the None
    output_reference_idx, extra_reference_date = pge_runconfig._compute_reference_dates(
        reference_datetimes, cslc_file_list, compressed_slc_plan=compressed_slc_plan
    )
    assert output_reference_idx == 0
    assert extra_reference_date is None

    # Now add compressed, and not that output reference index should be the latest one
    for num_compressed in range(1, 6):
        cslc_file_list = _make_frame_files(
            sensing_time_list=sensing_time_list, num_compressed=num_compressed
        )
        random.shuffle(cslc_file_list)
        output_reference_idx, extra_reference_date = (
            pge_runconfig._compute_reference_dates(
                reference_datetimes,
                cslc_file_list,
                compressed_slc_plan=compressed_slc_plan,
            )
        )
        assert output_reference_idx == num_compressed - 1

        assert extra_reference_date is None


@pytest.fixture
def overrides_file():
    return (
        Path(__file__).parent.parent
        / "configs/opera-disp-s1-algorithm-parameters-overrides-2025-09-15.json"
    )


def test_algorithm_overrides_hawaii(overrides_file, algorithm_parameters_file):
    orig_params = AlgorithmParameters.from_yaml(algorithm_parameters_file)

    # Hawaii
    for fid in [23210, 23211, 33038, 33039]:
        p2 = pge_runconfig._override_parameters(orig_params, overrides_file, fid)
        assert (
            p2.unwrap_options.preprocess_options.interpolation_similarity_threshold
            == 0.1
        )
        assert p2.recommended_similarity_threshold == 0.3

    # Mexico city
    for fid in [20688, 1088, 1089, 10860, 38246, 38247]:
        p2 = pge_runconfig._override_parameters(orig_params, overrides_file, fid)
        assert (
            p2.unwrap_options.preprocess_options.interpolation_similarity_threshold
            == 0.25
        )
        assert p2.recommended_similarity_threshold == 0.4


def test_algorithm_overrides_empty_frame(overrides_file, algorithm_parameters_file):
    orig_params = AlgorithmParameters.from_yaml(algorithm_parameters_file)

    # frame id with no override
    p4 = pge_runconfig._override_parameters(orig_params, overrides_file, 1234)
    assert p4.unwrap_options == orig_params.unwrap_options


def test_input_file_group_last_processed():
    """Test that InputFileGroup correctly handles last_processed field."""
    # Test with no last_processed (default)
    file_group = InputFileGroup(cslc_file_list=["test_file.h5"], frame_id=12345)
    assert file_group.last_processed is None

    # Test with last_processed datetime
    last_proc_date = datetime.datetime(2024, 3, 15, 12, 0, 0)
    file_group_with_date = InputFileGroup(
        cslc_file_list=["test_file.h5"], frame_id=12345, last_processed=last_proc_date
    )
    assert file_group_with_date.last_processed == last_proc_date


def _make_cslc_names(n, burst="T042-088905-IW1"):
    """Build ``n`` synthetic, burst-parseable CSLC filenames (distinct dates)."""
    return [Path(f"{burst}_202201{i + 1:02d}_20240624.h5") for i in range(n)]


_needs_anchor = pytest.mark.skipif(
    not pge_runconfig._DOLPHIN_HAS_ANCHOR,
    reason="dolphin lacks InterferogramNetwork.compressed_reference_anchor",
)


def _anchor(net) -> bool:
    return getattr(net, "compressed_reference_anchor", False)


def _skip_without_anchor(redo: bool) -> None:
    if not redo and not pge_runconfig._DOLPHIN_HAS_ANCHOR:
        pytest.skip("dolphin lacks InterferogramNetwork.compressed_reference_anchor")


class TestCreateForwardModeNetwork:
    """Tests for `_create_forward_mode_network` and its stack-depth guard."""

    def test_no_anchor_by_default(self):
        for n in (3, 4):
            assert _anchor(pge_runconfig._create_forward_mode_network(n)) is False

    @_needs_anchor
    def test_anchor_when_not_re_referencing(self):
        for n in (3, 4):
            net = pge_runconfig._create_forward_mode_network(n, redo_reference=False)
            assert net.compressed_reference_anchor is True

    @pytest.mark.skipif(
        pge_runconfig._DOLPHIN_HAS_ANCHOR, reason="only for older dolphin"
    )
    def test_older_dolphin_rejects_no_re_reference(self):
        with pytest.raises(ValueError, match="compressed_reference_anchor"):
            pge_runconfig._create_forward_mode_network(3, redo_reference=False)

    def test_nearest_3_indexes(self):
        net = pge_runconfig._create_forward_mode_network(3)
        assert net.indexes == [
            (-2, -1),
            (-3, -1),
            (-4, -1),
            (-3, -2),
            (-4, -2),
            (-4, -3),
        ]

    def test_nearest_4_indexes(self):
        # nearest-4 extends the nearest-3 network off the last date with the -5 date;
        # the final pair must be (-5, -4), not a duplicate of (-5, -2).
        net = pge_runconfig._create_forward_mode_network(4)
        assert net.indexes == [
            (-2, -1),
            (-3, -1),
            (-4, -1),
            (-3, -2),
            (-4, -2),
            (-4, -3),
            (-5, -1),
            (-5, -2),
            (-5, -3),
            (-5, -4),
        ]
        # No duplicated pairs snuck in
        assert len(net.indexes) == len(set(net.indexes))

    def test_no_file_list_skips_guard(self):
        # Without a file list there is nothing to count, so no assertion runs.
        net = pge_runconfig._create_forward_mode_network(3, cslc_file_list=None)
        assert len(net.indexes) == 6

    @pytest.mark.parametrize("nearest_n", [3, 4])
    def test_enough_slcs_passes(self, nearest_n):
        # A stack with exactly nearest_n + 1 SLCs is the minimum that works.
        files = _make_cslc_names(nearest_n + 1)
        net = pge_runconfig._create_forward_mode_network(
            nearest_n, cslc_file_list=files
        )
        assert net.indexes  # built successfully

    @pytest.mark.parametrize("nearest_n", [3, 4])
    def test_too_few_slcs_raises(self, nearest_n):
        # One short of the minimum -> InputValidationError with code 2001.
        files = _make_cslc_names(nearest_n)  # nearest_n < nearest_n + 1
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            pge_runconfig._create_forward_mode_network(nearest_n, cslc_file_list=files)
        assert exc_info.value.error_code == 2001

    def test_counts_across_multiple_bursts(self):
        # Depth is measured from a single burst; extra bursts don't inflate the count.
        files = _make_cslc_names(3, burst="T042-088905-IW1") + _make_cslc_names(
            3, burst="T042-088906-IW2"
        )
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            pge_runconfig._create_forward_mode_network(3, cslc_file_list=files)
        assert exc_info.value.error_code == 2001


class TestRunInputPrechecksToggle:
    """``run_input_prechecks`` (default true) gates every numbered precheck.

    Lives here rather than in ``test_main.py`` so the ``runconfig_minimum``
    fixture chain can be reused: the flag is a ``RunConfig`` field, and two of
    the three behaviors under test are only observable through a real runconfig.
    """

    def test_default_is_on(self, runconfig_minimum):
        assert runconfig_minimum.run_input_prechecks is True

    def test_missing_from_yaml_defaults_to_on(self, tmp_path, runconfig_minimum):
        # A runconfig written before this option existed must still load, with
        # the prechecks on -- the flag must never be effectively opt-in.
        f = tmp_path / "no_flag.yaml"
        runconfig_minimum.to_yaml(f)
        text = f.read_text()
        assert "run_input_prechecks" in text
        f.write_text(
            "\n".join(ln for ln in text.splitlines() if "run_input_prechecks" not in ln)
        )
        assert RunConfig.from_yaml(f).run_input_prechecks is True

    def test_yaml_roundtrip_when_off(self, tmp_path, runconfig_minimum):
        f = tmp_path / "off.yaml"
        runconfig_minimum.model_copy(update={"run_input_prechecks": False}).to_yaml(f)
        assert RunConfig.from_yaml(f).run_input_prechecks is False

    @pytest.fixture
    def shallow_forward_runconfig(self, runconfig_minimum):
        """Forward mode with a stack one date too shallow for nearest-3."""
        group = runconfig_minimum.input_file_group
        return runconfig_minimum.model_copy(
            update={
                "input_file_group": group.model_copy(
                    update={"cslc_file_list": group.cslc_file_list[:3]}
                ),
                "primary_executable": PrimaryExecutable(product_type="DISP_S1_FORWARD"),
            }
        )

    def test_2001_raised_when_on(self, shallow_forward_runconfig):
        # 2001 is the one precheck that runs in `to_workflow`, not `main.run`.
        with pytest.raises(InputValidationError) as excinfo:
            shallow_forward_runconfig.to_workflow()
        assert excinfo.value.error_code == 2001

    def test_2001_skipped_when_off(self, shallow_forward_runconfig):
        w = shallow_forward_runconfig.model_copy(
            update={"run_input_prechecks": False}
        ).to_workflow()
        # Same network as always -- only the depth check is withheld.
        assert w.interferogram_network.indexes == [
            (-2, -1),
            (-3, -1),
            (-4, -1),
            (-3, -2),
            (-4, -2),
            (-4, -3),
        ]

    @staticmethod
    def _run_to_first_workflow_call(monkeypatch, cfg, pge_runconfig):
        """Call ``main.run``, recording prechecks and stopping at the workflow."""
        called: list[str] = []
        for name in (
            "_assert_no_compressed_slc_conflicts",
            "_assert_forward_mode_compressed",
            "_assert_no_large_temporal_gaps",
        ):
            monkeypatch.setattr(
                main, name, lambda *_a, _n=name, **_k: called.append(_n)
            )

        class _StopBeforeProcessing(Exception):
            pass

        def _stop(*_args, **_kwargs):
            raise _StopBeforeProcessing

        monkeypatch.setattr(main, "run_displacement", _stop)
        with pytest.raises(_StopBeforeProcessing):
            main.run(cfg, pge_runconfig=pge_runconfig)
        return called

    def test_main_run_calls_prechecks_when_on(self, monkeypatch, runconfig_minimum):
        called = self._run_to_first_workflow_call(
            monkeypatch, runconfig_minimum.to_workflow(), runconfig_minimum
        )
        # Historical, so the forward-only 2000 check is not among them.
        assert called == [
            "_assert_no_compressed_slc_conflicts",
            "_assert_no_large_temporal_gaps",
        ]

    def test_main_run_skips_prechecks_when_off(self, monkeypatch, runconfig_minimum):
        cfg = runconfig_minimum.to_workflow()
        off = runconfig_minimum.model_copy(update={"run_input_prechecks": False})
        assert self._run_to_first_workflow_call(monkeypatch, cfg, off) == []


class TestAssertNoLargeTemporalGaps:
    """Tests for `_assert_no_large_temporal_gaps` (error 1000)."""

    def test_contiguous_stack_passes(self):
        files = [Path("s_20200101.h5"), Path("s_20200601.h5"), Path("s_20210101.h5")]
        # No return value; simply must not raise.
        assert _assert_no_large_temporal_gaps(files) is None

    def test_large_gap_raises(self):
        files = [Path("s_20160101.h5"), Path("s_20190301.h5")]  # ~3.1 year gap
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            _assert_no_large_temporal_gaps(files)
        assert exc_info.value.error_code == 1000

    def test_compressed_dates_excluded_from_gap(self):
        # A compressed SLC sitting inside the gap must not "fill" it: only real-SLC
        # dates are scanned, so the >2-year gap between the reals still raises.
        files = [
            Path("s_20160101.h5"),
            Path("compressed_20170101_20160101_20170101.tif"),
            Path("s_20190301.h5"),
        ]
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            _assert_no_large_temporal_gaps(files)
        assert exc_info.value.error_code == 1000

    def test_gap_just_under_limit_passes(self):
        # ~1.9 years apart -> under the 2-year limit.
        files = [Path("s_20200101.h5"), Path("s_20211101.h5")]
        assert _assert_no_large_temporal_gaps(files) is None


class TestAssertForwardModeCompressed:
    """Tests for `_assert_forward_mode_compressed` (error 2000)."""

    def test_no_compressed_raises(self):
        files = [Path("s_20200101.h5"), Path("s_20200113.h5")]
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            _assert_forward_mode_compressed(files)
        assert exc_info.value.error_code == 2000

    def test_with_compressed_passes(self):
        files = [
            Path("compressed_20170430_20170217_20170430.tif"),
            Path("s_20200101.h5"),
        ]
        assert _assert_forward_mode_compressed(files) is None


class TestBurstGroupingFallback:
    """The prechecks must not crash on filenames without a parseable burst ID.

    `opera_utils.group_by_burst` raises a bare `ValueError` on such names.
    Real OPERA CSLC/CCSLC filenames always carry a burst ID, but a precheck
    that dies with an uncoded exception before it runs defeats its own
    purpose, so the grouping falls back to a single pooled group instead.
    """

    NO_BURST_ID = [
        Path("compressed_20170430_20170217_20170430.tif"),
        Path("s_20200101.h5"),
        Path("s_20200113.h5"),
    ]

    def test_group_by_burst_falls_back_to_single_group(self):
        grouped = main._group_by_burst(self.NO_BURST_ID)
        assert list(grouped) == [None]
        assert grouped[None] == self.NO_BURST_ID

    def test_group_by_burst_uses_real_ids_when_parseable(self):
        files = _make_cslc_names(2, burst="T042-088905-IW1")
        assert list(main._group_by_burst(files)) == ["t042_088905_iw1"]

    def test_group_by_burst_empty_list(self):
        # group_by_burst itself does not handle an empty list.
        assert main._group_by_burst([]) == {}

    @pytest.mark.parametrize(
        "func",
        [
            _assert_no_large_temporal_gaps,
            _assert_forward_mode_compressed,
            main._assert_no_compressed_slc_conflicts,
        ],
    )
    def test_checks_do_not_raise_valueerror_on_unparseable_names(self, func):
        # Must pass cleanly, not die with "Could not parse burst id from ...".
        assert func(self.NO_BURST_ID) is None

    def test_pooled_grouping_still_detects_conflicts(self):
        # Falling back to one group must not silently disable the checks:
        # the real SLC here sits on the CCSLC's own reference date (1001).
        files = [
            Path("compressed_20170430_20170217_20170430.tif"),
            Path("s_20170430.h5"),
        ]
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            main._assert_no_compressed_slc_conflicts(files)
        assert exc_info.value.error_code == 1001

    def test_mixed_parseability_pools_both_sides(self):
        # CCSLC name parses, real name does not. Grouping them separately would
        # leave no bursts in common and skip the check entirely; both must be
        # pooled so the 1002 conflict is still caught.
        files = [
            Path("compressed_t042_088905_iw1_20200601_20200101_20200601.h5"),
            Path("s_20200101.h5"),
        ]
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            main._assert_no_compressed_slc_conflicts(files, "DISP_S1_FORWARD")
        assert exc_info.value.error_code == 1002


class TestCodeReviewRegressions:
    """Regressions for issues found in the independent review of this branch."""

    def test_2001_checks_every_burst_not_just_the_first(self):
        # The first burst is deep enough, a later one is not. Sampling only the
        # first burst let this through to an IndexError in
        # dolphin.interferogram._make_ifg_pairs.
        files = _make_cslc_names(4, burst="T042-088905-IW1") + _make_cslc_names(
            2, burst="T042-088906-IW2"
        )
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            pge_runconfig._create_forward_mode_network(3, cslc_file_list=files)
        assert exc_info.value.error_code == 2001
        # The short burst must be named, not the healthy one.
        assert "088906" in str(exc_info.value)

    def test_2001_passes_when_every_burst_is_deep_enough(self):
        files = _make_cslc_names(4, burst="T042-088905-IW1") + _make_cslc_names(
            4, burst="T042-088906-IW2"
        )
        assert pge_runconfig._create_forward_mode_network(
            3, cslc_file_list=files
        ).indexes

    def test_compressed_in_directory_name_does_not_crash_prechecks(self):
        # `is_compressed` matches on the whole path, so a real CSLC staged under
        # a directory containing "compressed" is misread as a CCSLC. Its name
        # yields only one date, which used to IndexError out of the very check
        # that exists to raise coded errors.
        files = [
            Path("compressed_slcs/T042-088905-IW1_20220101_20240624.h5"),
            Path("T042-088905-IW1_20220113_20240624.h5"),
        ]
        assert main._assert_no_compressed_slc_conflicts(files) is None
        assert (
            main._assert_no_compressed_slc_conflicts(files, "DISP_S1_FORWARD") is None
        )

    def test_real_ccslc_still_validated_alongside_an_unparseable_one(self):
        # The skip must not swallow a genuine conflict sitting next to it.
        files = [
            Path("compressed_slcs/T042-088905-IW1_20220101_20240624.h5"),
            Path("compressed_t042_088905_iw1_20220301_20220101_20220301.h5"),
            Path("T042-088905-IW1_20220301_20240624.h5"),
        ]
        with pytest.raises(pge_runconfig.InputValidationError) as exc_info:
            main._assert_no_compressed_slc_conflicts(files)
        assert exc_info.value.error_code == 1001


class TestForwardRedoReference:
    """`forward_redo_reference: false` keeps a forward product on the cCSLC epoch."""

    def test_on_by_default(self):
        assert AlgorithmParameters().forward_redo_reference is True

    @pytest.fixture
    def forward_runconfig(self, runconfig_minimum, tmp_path):
        def _make(redo: bool):
            f = tmp_path / f"algo_redo_{redo}.yaml"
            AlgorithmParameters(forward_redo_reference=redo).to_yaml(f)
            dyn = runconfig_minimum.dynamic_ancillary_file_group.model_copy(
                update={"algorithm_parameters_file": f}
            )
            return runconfig_minimum.model_copy(
                update={
                    "dynamic_ancillary_file_group": dyn,
                    "primary_executable": PrimaryExecutable(
                        product_type="DISP_S1_FORWARD"
                    ),
                    # The fixture stack has no compressed SLCs (error 2000).
                    "run_input_prechecks": False,
                }
            )

        return _make

    @pytest.mark.parametrize("redo", [False, True])
    def test_reaches_the_workflow_network(self, forward_runconfig, redo):
        _skip_without_anchor(redo)
        w = forward_runconfig(redo).to_workflow()
        assert _anchor(w.interferogram_network) is (not redo)

    def test_historical_is_untouched(self, runconfig_minimum, tmp_path):
        f = tmp_path / "algo.yaml"
        AlgorithmParameters(forward_redo_reference=False).to_yaml(f)
        dyn = runconfig_minimum.dynamic_ancillary_file_group.model_copy(
            update={"algorithm_parameters_file": f}
        )
        w = runconfig_minimum.model_copy(
            update={"dynamic_ancillary_file_group": dyn}
        ).to_workflow()
        assert _anchor(w.interferogram_network) is False

    @pytest.mark.parametrize("redo", [False, True])
    def test_main_re_references_only_when_on(
        self, monkeypatch, forward_runconfig, redo
    ):
        from types import SimpleNamespace

        import dolphin.timeseries

        _skip_without_anchor(redo)
        rc = forward_runconfig(redo)
        cfg = rc.to_workflow()
        redone: list = []

        def _fake_redo(ts, res, ref_date, **_kw):
            redone.append(ref_date)
            return ts, res

        class _Stop(Exception):
            pass

        def _stop(*_a, **_k):
            raise _Stop

        monkeypatch.setattr(
            main,
            "run_displacement",
            lambda **_k: SimpleNamespace(
                timeseries_paths=[], timeseries_residual_paths=[]
            ),
        )
        monkeypatch.setattr(dolphin.timeseries, "_redo_reference", _fake_redo)
        # The first step after the re-reference in forward mode.
        monkeypatch.setattr(main, "_filter_before_last_processed", _stop)
        with pytest.raises(_Stop):
            main.run(cfg, pge_runconfig=rc)
        assert len(redone) == int(redo)

    def test_anchor_is_not_a_parameter(self):
        import io

        buf = io.StringIO()
        AlgorithmParameters().to_yaml(buf)
        assert "compressed_reference_anchor" not in buf.getvalue()
        schema = AlgorithmParameters.model_json_schema()
        ref = schema["properties"]["interferogram_network"]["$ref"].split("/")[-1]
        assert "compressed_reference_anchor" not in schema["$defs"][ref]["properties"]
        with pytest.raises(ValueError, match="forward_redo_reference"):
            AlgorithmParameters(
                interferogram_network={"compressed_reference_anchor": True}
            )

    @pytest.mark.parametrize("redo", [False, True])
    def test_from_workflow_keeps_the_setting(self, forward_runconfig, tmp_path, redo):
        _skip_without_anchor(redo)
        rc = forward_runconfig(redo)
        algo_file = tmp_path / "roundtrip.yaml"
        RunConfig.from_workflow(
            rc.to_workflow(),
            frame_id=rc.input_file_group.frame_id,
            processing_mode="forward",
            algorithm_parameters_file=algo_file,
        )
        assert AlgorithmParameters.from_yaml(algo_file).forward_redo_reference is redo
