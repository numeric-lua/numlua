# Changelog

## Unreleased

### Added

- Add FFT module families (fft/ifft, rfft/irfft, fft2/ifft2, fftn/ifftn,
  rfft2/irfft2, rfftn/irfftn, hfft/ihfft) over `torch.fft`.
- Add linalg.eig/eigvals complex outputs, complex64/complex128 aliases and
  metadata, and complex array/asarray/astype construction.
- Make real/imag/conj/angle/real_if_close and mean/average/var/std complex-aware.
- Add complex support to isclose/allclose, sign, nan_to_num, isreal/iscomplex,
  and array2string.
- Preserve complex dtypes in linalg helpers and add complex around/sort/nan
  reduction support.
- Add lib metadata/doc/introspect compatibility helpers and lib.scimath/emath
  complex-branch math functions.
- Add complex support to trapezoid/gradient/interp/convolve/correlate and median.
- Add polynomial power-basis constants and polynomial.polyutils helpers.
- Conjugate complex first operands in vecdot/vdot, add polyutils as_series and
  format_float, and add eig-based linalg.sqrtm for real matrices.
- Add complex support to quantile/percentile/nanmedian and complex polyval.
- Add complex NaN-aware nanquantile/nanpercentile/nancumsum/nancumprod and
  complex unique/set helpers.
- Add complex support to sort_complex, partition/argpartition, searchsorted,
  unique axis, and Hermitian cov/corrcoef.
- Add complex support to lexsort, bincount weights, polyfit, and ascending
  polynomial polyval/polyvalfromroots.
- Add complex evaluation support to Chebyshev/Legendre/Hermite/HermiteE/
  Laguerre `*val` helpers.
- Support complex roots and complex coefficient arithmetic in legacy and
  power-basis polynomial helpers.
- Add complex add/sub/trim/mulx support to Chebyshev/Legendre/Hermite/
  HermiteE/Laguerre basis helpers.
- Add complex derivative/integral support to Chebyshev/Legendre/Hermite/
  HermiteE/Laguerre basis helpers.
- Add complex multiplication/division/power and basis-to-power conversions to
  Chebyshev/Legendre/Hermite/HermiteE/Laguerre helpers.
- Add complex roots/fromroots support to the five polynomial basis helpers and
  fix complex `numlua.poly` factor ordering.
- Add complex companion matrix support to power-basis and the five polynomial
  basis helpers.
- Add lexicographic complex support for max/min/argmax/argmin/ptp/minmax and
  nanmin/nanmax/nanargmin/nanargmax.
- Support complex values in polynomial polyfromroots/chebinterpolate and
  complex scalar arguments in basis/power line helpers.
- Add complex clip, complex weights/density in histogram/histogram2d/
  histogramdd, and complex endpoints in linspace.
- Add complex scalar fills to full/full_like, complex dtype support to
  eye/identity, complex endpoints to arange/logspace/geomspace.
- Add complex slogdet/cond/lu/sqrtm support and complex sinc.
- Fix complex cond result dtype (real) and complex slogdet sign output.
- Add callable polynomial class facades (Polynomial/Chebyshev/Legendre/
  Hermite/HermiteE/Laguerre) with arithmetic, calculus, roots, companion,
  domain/window mapping, basis/identity/fromroots/fit factories.
- Add polynomial class convert/cutdeg/truncate/linspace/mapparms/has_same*
  methods and Chebyshev.interpolate.
- Make polynomial class convert/deriv/integ/roots/fit respect domain/window
  mapping.
- Add polynomial class NumPy-order convert, mapped identity/fromroots, cast,
  basis_name, and has_sametype.
- Add compatibility modules `exceptions`, `dtypes` (including
  register_dlpack_dtype), `typing`, and `lib.mixins`.
- Add 2-component cross, matrix semantics for linalg.norm without dim,
  float32/float16 nextafter/spacing, and svd compute_uv=false.
- Add complex branches for tan/asin/acos/atan and sinh/cosh/asinh/acosh/atanh.
- Add complex branches for exp2/expm1/log2/log10/cbrt and degree/radian
  conversions.
- Add complex64/complex128 support to text I/O: savetxt complex notation,
  loadtxt/genfromtxt parsing and complex fill values, fromstring/fromregex.
- Make real-only helpers reject complex inputs explicitly (modf, frexp,
  ldexp, copysign, heaviside, signbit, i0, fabs, hypot).
- Add complex Hermitian `linalg.eigh`/`eigvalsh` with real eigenvalues and
  complex unitary eigenvectors; `eigvalsh` now returns only values for real
  inputs; reject complex `logaddexp`/`logaddexp2`/`fmod`.
- Add einsum repeated labels (diagonal/trace) and ellipsis broadcasting;
  reject complex maximum/minimum/fmax/fmin/remainder/divmod/floor_divide.
- Add N-D `block`, einsum implicit outputs, and compatibility helpers
  `bmat`/`asmatrix`/`mat`/`disp`/`sctypes`.
- Add NumPy constants/newaxis, `geterrobj`/`seterrobj`, `deprecate` decorators,
  top-level `add_newdoc`/`add_newdoc_ufunc`, and row-level complex savetxt fmt.
- Add `numlua.warnings` module with filters/capture and testing helpers
  `assert_warns`/`assert_no_warnings`/`assert_array_compare`.
- Reject complex `unwrap`, preserve integer dtypes for integer periods, add
  `testing.suppress_warnings`, and top-level `byte_bounds`/`tracemalloc_domain`.
- Extend `frombuffer`/binary `fromstring` to complex64/complex128/int64/float16
  and add `Generator.permuted`, `Generator.spawn`, and `Generator.random`
  dtype/out options.
- Extend `tobytes` to int64/float16/complex dtypes; add `SeedSequence`, bit
  generator constructors, and synchronized `Generator.bit_generator`.
- Support complex `linalg.eig`/`eigvals`, complex raw/text `fromfile`/`tofile`,
  and reject complex `isposinf`/`isneginf`.
- Generalize `linalg.kron` to N-D/mixed-rank/complex, add `format_parser`, and
  add testing utilities (`build_err_msg`, `jiffies`, decorate/GC helpers).
- Add multi-operand einsum/einsum_path, complex poly1d preservation/ops, and
  top-level `info`/`source`/`lookfor` introspection helpers.
- Support complex poly1d coefficient assignment/scalar division and add
  testing jiffies/memusage/measure/runstring/temppath/clear_and_catch_warnings.

### Tests

- 2061 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_fft_api.lua` covers FFT transform families;
  `test_eig_complex.lua` covers eig/eigvals and complex dtype support;
  `test_complex_helpers.lua` covers complex-aware reductions and helpers;
  `test_complex_more.lua` covers complex closeness/sign/nan_to_num/printing;
  `test_complex_ops_more.lua` covers complex linalg/rounding/nan/sort;
  `test_lib_compat_scimath.lua` covers lib compatibility and scimath;
  `test_complex_numeric_more.lua` covers complex numeric helpers;
  `test_polyutils_constants.lua` covers polynomial constants and polyutils;
  `test_vecdot_polyutils_sqrtm.lua` covers vecdot/vdot, polyutils series/format,
  and sqrtm;
  `test_complex_stats_quantile_polyval.lua` covers complex stats/polyval;
  `test_complex_nan_unique.lua` covers complex NaN ops and unique/set helpers;
  `test_complex_misc_more.lua` covers complex sort/search/cov helpers;
  `test_complex_poly_bin_lex.lua` covers complex lexsort/bincount/polyfit/polyval;
  `test_polynomial_complex_eval.lua` covers complex basis evaluations;
  `test_complex_poly_roots_arith.lua` covers complex roots/arithmetic;
  `test_polynomial_basis_complex_arith.lua` covers basis add/sub/trim/mulx;
  `test_polynomial_basis_complex_calc.lua` covers basis der/int;
  `test_polynomial_basis_complex_muldiv.lua` covers basis mul/div/pow/conversions;
  `test_polynomial_basis_complex_roots.lua` covers basis roots/fromroots;
  `test_polynomial_companion_complex.lua` covers complex companion matrices;
  `test_complex_extrema.lua` covers complex extrema/arg-extrema/nan extrema;
  `test_polynomial_complex_line_interp.lua` covers complex
  polyfromroots/chebinterpolate/line helpers;
  `test_complex_clip_hist_linspace.lua` covers complex clip/histogram/linspace;
  `test_complex_constructors_space.lua` covers complex constructors/spaces;
  `test_complex_linalg_more.lua` covers complex slogdet/cond/lu/sqrtm/sinc;
  `test_polynomial_classes.lua` covers polynomial class facades;
  `test_polynomial_class_more.lua` covers class convert/cutdeg/truncate/
  linspace/mapparms/interpolate;
  `test_polynomial_class_mapping.lua` covers class domain/window mapping;
  `test_polynomial_class_parity.lua` covers class convert/identity/fromroots/
  cast/type metadata;
  `test_compat_modules.lua` covers exceptions/dtypes/typing/lib.mixins;
  `test_parity_misc_round2.lua` covers cross/norm/nextafter/spacing/svd;
  `test_complex_trig_hyperbolic.lua` covers complex trig/hyperbolic helpers;
  `test_complex_exp_log_angle.lua` covers complex exp/log/cbrt/degrees;
  `test_txt_complex.lua` covers complex text I/O;
  `test_complex_rejections.lua` covers complex rejection errors;
  `test_complex_eigh_rejections.lua` covers complex eigh and rejections;
  `test_einsum_repeated_ellipsis.lua` covers repeated/ellipsis einsum;
  `test_complex_rejections2.lua` covers max/min/div rejection errors;
  `test_block_nd_compat_round3.lua` covers N-D block/einsum/bmat/asmatrix/disp/sctypes;
  `test_compat_round4.lua` covers constants/error objects/decorators/doc helpers/row fmt;
  `test_warnings_testing_round5.lua` covers warnings/testing helpers;
  `test_unwrap_round6.lua` covers unwrap/suppress_warnings/aliases;
  `test_buffer_random_round7.lua` covers buffer dtypes/Generator helpers;
  `test_tobytes_random_round8.lua` covers tobytes/SeedSequence/bit generators;
  `test_eig_rawio_round9.lua` covers complex eig/fromfile/tofile/rejections;
  `test_kron_format_parser_round10.lua` covers kron/format_parser/testing;
  `test_einsum_poly_info_round11.lua` covers multi-einsum/poly1d/info helpers;
  `test_poly1d_testing_round12.lua` covers poly1d complex/testing helpers.

## [0.32.0] — 2026-12-26

### Added

- Add full=true least-squares diagnostics to polynomial-module fits.
- Legacy polyfit full returns rcond, supports cov="unscaled" and 2-D y; legacy
  polynomial helpers accept poly1d operands.
- Add poly1d reverse scalar arithmetic, coefficient assignment, and polyval
  composition.
- Add numlua.testing assertion helpers.
- Add testing assert_almost_equal/assert_array_less/assert_string_equal/
  assert_raises_regex/assert_approx_equal helpers.
- Add lib.Arrayterator buffered iteration and flatiter helpers.
- Add lib.npyio.NpzFile wrapper and version metadata aliases.
- Add random.default_rng independent Generator object.
- Add remaining Generator distribution wrapper methods.
- Add lib.npyio.DataSource local path helpers.
- Add N-D and axis-aware trim_zeros (NumPy 2.2 parity).
- Add axis-table support to minmax/var/std/nanvar/nanstd.
- Add axis-table support to sum/prod/mean/ptp/nanmin/nanmax.
- Add axis-table support to nansum/nanprod/nanmean/median/nanmedian.
- Add axis-table support to max/min/any/all/count_nonzero.
- Add axis-table support to quantile/percentile/nanquantile/nanpercentile and
  average.
- Add average keepdims, iqr table axes, meshgrid dtype promotion, show_runtime
  mode, and bool dtype alias.
- Add N-D axis shuffle/permutation and show_config mode.
- Accept poly1d objects as array-like inputs across facade modules.
- Accept poly1d in comparisons, ufuncs, and npy/npz writers.
- Add savetxt poly1d support, frombuffer/fromiter/fromstring like options, and
  eager lib.format.open_memmap.
- Promote dtypes in append/concatenate/stack/block and stacking wrappers.
- Promote mixed dtypes in dot/inner/outer/cross/kron.
- Promote mixed dtypes in matmul/tensordot/einsum/vdot/multi_dot.
- Promote mixed dtypes in vecdot/matvec/vecmat/solve and trapezoid/trapz.
- Promote non-floating/mixed dtypes across linalg decomposition and solve helpers.
- Add `.gz` text I/O for loadtxt/genfromtxt/fromregex/savetxt when zlib is
  available and expose the top-level `memmap` alias.
- Make flatiter a callable object with base/index/reset/copy, add linewidth
  alias and formatter category/all fallbacks, and add ULP assertion helpers.

### Tests

- 1826 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_fit_full.lua` covers polynomial-module fit full diagnostics;
  `test_polyfit_legacy_more.lua` covers legacy polyfit and poly1d interop;
  `test_poly1d_more.lua` covers poly1d reverse ops/assignment/composition;
  `test_testing_helpers.lua` covers numlua.testing assertions;
  `test_testing_helpers_more.lua` covers additional testing helpers;
  `test_arrayterator_flatiter.lua` covers Arrayterator/flatiter iteration;
  `test_npzfile_version.lua` covers NpzFile/version metadata;
  `test_random_generator.lua` covers default_rng/Generator methods;
  `test_random_generator_more.lua` covers remaining Generator distributions;
  `test_datasource.lua` covers DataSource path helpers;
  `test_trim_zeros_nd.lua` covers N-D trim_zeros axes/trim modes;
  `test_reduction_axis_tables.lua` covers table-axis reductions;
  `test_reduction_axis_tables_more.lua` covers more reductions with axis tables;
  `test_reduction_axis_tables_extra.lua` covers remaining table-axis reductions;
  `test_reduction_axis_tables_boolean.lua` covers max/min/any/all/count_nonzero;
  `test_quantile_average_axis_tables.lua` covers quantile/percentile/average axes;
  `test_average_meshgrid_misc.lua` covers average/iqr/meshgrid/show_runtime/bool;
  `test_shuffle_axis_showconfig.lua` covers N-D shuffles and show_config modes;
  `test_poly1d_arraylike.lua` covers poly1d array-like coercion;
  `test_poly1d_io_ufunc.lua` covers poly1d comparisons/ufuncs/IO;
  `test_io_like_memmap.lua` covers IO like/savetxt/open_memmap;
  `test_combine_promotion.lua` covers combining dtype promotion;
  `test_product_promotion.lua` covers product dtype promotion;
  `test_product_more_promotion.lua` covers matmul/tensordot/einsum/vdot/multi_dot
  dtype promotion;
  `test_linear_promotion.lua` covers vecdot/matvec/vecmat/solve/trapezoid
  promotion;
  `test_linalg_int_promotion.lua` covers linalg integer/mixed dtype promotion;
  `test_gzip_text_memmap.lua` covers gzip text I/O and top-level memmap;
  `test_flatiter_print_ulp.lua` covers flatiter/printoptions/ULP helpers.

## [0.31.0] — 2026-12-23

### Added

- Add NumPy 2.x `permuted`/linalg aliases.
- Add `positive`/`absolute` and inverse-hyperbolic aliases.
- Add `conjugate`/`fabs`/`true_divide` aliases and `real_if_close`/`asfarray`.
- Add `kron`, `r_`/`c_`, top-level `vdot`, and `asanyarray`.
- Support `count = -1` in frombuffer/fromiter/unpackbits and add fmax/fmin.
- Add floor_divide/float_power, real roots, and table clip bounds.
- Add financial helpers fv/pv/pmt/nper/npv.
- Add `atleast_nd` and numeric constants `pi`/`e`/`inf`/`nan`.
- Add financial ipmt/ppmt/irr/mirr/rate and correct npv discounting.
- Add window functions kaiser/hanning/hamming/blackman/bartlett.
- Add boxcar/triang/cosine/blackmanharris/barthann windows.
- Add parzen/nuttall/bohman/flattop/exponential windows.
- Add gaussian/general_gaussian/general_cosine/general_hamming and euler_gamma.
- Add asarray_chkfinite/require and linalg.cross/matmul/outer aliases.
- Add expand_dims/chebwin, sort/argsort kind, and extended finfo fields.
- Add `sorted=false` support to unique and unique_* wrappers.
- Add elementwise comparison ufuncs.
- Accept integer tables in bitwise operations.
- Extend gcd/lcm to all integer dtypes, tables, and broadcasting.
- Infer table dtypes in promotion helpers and add round decimals.
- Add additional quantile interpolation methods.
- Add inverted_cdf/averaged_inverted_cdf/closest_observation and fft helpers.
- Validate squeeze axes and accept axis tables in squeeze/unsqueeze.
- Add genfromtxt compatibility options usemask/loose/case_sensitive/defaultfmt/
  excludelist.
- Add numlua.lib.stride_tricks as_strided and aliases.
- Add numlua.polynomial.chebyshev series helpers.
- Add Chebyshev chebint/chebdiv/chebpow/chebvander/chebtrim.
- Add Chebyshev 2-D/3-D/grid evaluation and least-squares fitting.
- Add Chebyshev roots/weight/Gauss quadrature/interpolation/constants.
- Add Chebyshev points/line/mulx/companion matrix.
- Correct Chebyshev point ordering and scaled companion; add basis conversion
  and chebfromroots.
- Add Chebyshev 2-D/3-D Vandermonde, pad lower-rank coefficients, and match
  first-kind interpolation.
- Add chebvalnd, multidimensional chebval, chebpow limit, weighted chebfit.
- Add basic Legendre series helpers.
- Add Legendre derivative/integral/line/trim/constants; fix chebline zero slope.
- Add Legendre weight/Gauss quadrature/fit/basis conversions.
- Add Legendre fromroots/roots/companion and 2-D/3-D evaluation.
- Add Legendre valnd, grid2d/grid3d, and vander2d/vander3d.
- Add Legendre mul/div/pow and multidimensional legval.
- Add basic Hermite series helpers.
- Add Hermite derivative/integral/line/trim/constants.
- Add Hermite multiply/divide/power and basis conversions.
- Add Hermite fromroots/roots/companion and 2-D/3-D evaluation.
- Add Hermite valnd, grid2d/grid3d, and vander2d/vander3d.
- Add Hermite weight/Gauss quadrature/fit and multidimensional hermval.
- Add basic Laguerre series helpers.
- Add Laguerre derivative/integral/line/trim/constants.
- Add Laguerre multiply/divide/power and basis conversions.
- Add Laguerre fromroots/roots/companion and 2-D/3-D evaluation.
- Add Laguerre valnd, grid2d/grid3d, and vander2d/vander3d.
- Add Laguerre weight/Gauss quadrature/fit and multidimensional lagval.
- Add basic probabilists' Hermite (`hermite_e`) helpers.
- Add probabilists' Hermite derivative/integral/line/trim/constants.
- Add probabilists' Hermite multiply/divide/power and basis conversions.
- Add probabilists' Hermite fromroots/roots/companion and 2-D/3-D evaluation.
- Add probabilists' Hermite valnd, grid2d/grid3d, and vander2d/vander3d.
- Add probabilists' Hermite weight/Gauss/fit and multidimensional hermeval.
- Start numlua.polynomial.polynomial ascending power-basis module.
- Add ascending polys mul/div/pow/der/int.
- Add ascending polynomial trim/line/fromroots/roots/companion helpers.
- Add ascending polynomial fit/basis conversions/2-D/3-D evaluation.
- Add ascending polynomial valnd, grid2d/grid3d, and vander2d/vander3d.
- Add multidimensional polyval, polyvalfromroots, and s_/index_exp aliases.
- Add minmax/iterable/little_endian, top-level matvec/vecmat aliases, and
  array-like matvec/vecmat.
- Add top_k, typecodes/sctypeDict, and scalar/category dtype aliases.
- Add error-state/buffer compatibility helpers and pow/True_/False_ aliases.
- Add asfortranarray/isfortran layout helpers and busday calendar functions.
- Add busdaycalendar, errstate callback wrapper, sort_complex, and einsum_path.
- Add lib.array_utils normalization/byte_bounds and memory-sharing helpers.
- Add lib.format NPY magic/header/metadata inspection helpers.
- Add lib.format descriptor conversion and header/array-writing helpers.
- Add random get_state/set_state, format.read_array/isfileobj, and lib.npyio.
- Add NumpyVersion, set_string_function, and introspection utilities.
- Accept NumPy compatibility options in load/loadz/fromfile/loadtxt/genfromtxt.
- Add legacy poly1d object with evaluation/arithmetic/calculus.

### Tests

- 1686 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_numpy2_aliases.lua` covers NumPy 2.x aliases;
  `test_more_aliases.lua` covers positive/absolute/hyperbolic aliases;
  `test_more_numpy_aliases.lua` covers conjugate/fabs/asfarray;
  `test_kron_r_c.lua` covers kron/r_/c_/vdot inputs;
  `test_counts_fmax.lua` covers count=-1 and fmax/fmin;
  `test_floor_roots.lua` covers floor/float_power/roots/clip;
  `test_financial.lua` covers fv/pv/pmt/nper/npv;
  `test_atleast_nd_constants.lua` covers atleast_nd and constants;
  `test_financial_more.lua` covers ipmt/ppmt/irr/mirr/rate;
  `test_windows.lua` covers NumPy window functions;
  `test_windows_more.lua` covers additional NumPy windows;
  `test_windows_extra.lua` covers parzen/nuttall/bohman/flattop/exponential;
  `test_windows_general.lua` covers gaussian/general windows;
  `test_require_aliases.lua` covers require/chkfinite and linalg aliases;
  `test_expand_cheb_kind.lua` covers expand_dims/chebwin/kind/finfo;
  `test_unique_unsorted.lua` covers unique sorted=false;
  `test_comparison_ufuncs.lua` covers comparison predicate ufuncs;
  `test_bitwise_tables.lua` covers bitwise table inputs;
  `test_gcd_full.lua` covers full-dtype gcd/lcm;
  `test_dtype_tables_round.lua` covers table dtype inference and round decimals;
  `test_quantile_methods_more.lua` covers additional quantile methods;
  `test_quantile_fft_helpers.lua` covers quantile/fft helper functions;
  `test_squeeze_axes.lua` covers squeeze/unsqueeze axis tables;
  `test_genfromtxt_options.lua` covers new genfromtxt options;
  `test_stride_tricks.lua` covers numlua.lib.stride_tricks;
  `test_chebyshev.lua` covers Chebyshev series helpers;
  `test_chebyshev_more.lua` covers Chebyshev integration/division/vander;
  `test_chebyshev_nd_fit.lua` covers Chebyshev 2-D/3-D/grid/fit;
  `test_chebyshev_extra.lua` covers Chebyshev roots/weights/Gauss/interpolate;
  `test_chebyshev_basis.lua` covers Chebyshev points/line/mulx/companion;
  `test_chebyshev_convert.lua` covers cheb2poly/poly2cheb/chebfromroots;
  `test_chebyshev_vander_nd.lua` covers 2-D/3-D Vandermonde and padding;
  `test_chebyshev_nd_power_fit.lua` covers chebvalnd/ND val/pow/fit;
  `test_legendre.lua` covers basic Legendre helpers;
  `test_legendre_more.lua` covers Legendre calculus/line/trim/constants;
  `test_legendre_more2.lua` covers Legendre weight/Gauss/fit/conversions;
  `test_legendre_nd_companion.lua` covers Legendre roots/companion/ND val;
  `test_legendre_nd_more.lua` covers Legendre valnd/grid/vander ND;
  `test_legendre_arithmetic.lua` covers Legendre mul/div/pow/ND val;
  `test_hermite.lua` covers basic Hermite helpers;
  `test_hermite_more.lua` covers Hermite calculus/line/trim/constants;
  `test_hermite_arithmetic.lua` covers Hermite mul/div/pow/conversions;
  `test_hermite_nd_companion.lua` covers Hermite roots/companion/ND val;
  `test_hermite_nd_more.lua` covers Hermite valnd/grid/vander ND;
  `test_hermite_nd_power_fit.lua` covers Hermite weight/Gauss/fit/ND val;
  `test_laguerre.lua` covers basic Laguerre helpers;
  `test_laguerre_more.lua` covers Laguerre calculus/line/trim/constants;
  `test_laguerre_arithmetic.lua` covers Laguerre mul/div/pow/conversions;
  `test_laguerre_nd_companion.lua` covers Laguerre roots/companion/ND val;
  `test_laguerre_nd_more.lua` covers Laguerre valnd/grid/vander ND;
  `test_laguerre_nd_power_fit.lua` covers Laguerre weight/Gauss/fit/ND val;
  `test_hermite_e.lua` covers basic probabilists' Hermite helpers;
  `test_hermite_e_more.lua` covers probabilists' Hermite calculus/trim/line;
  `test_hermite_e_arithmetic.lua` covers probabilists' Hermite arithmetic;
  `test_hermite_e_nd_companion.lua` covers probabilists' Hermite roots/ND val;
  `test_hermite_e_nd_more.lua` covers probabilists' Hermite valnd/grid/vander ND;
  `test_hermite_e_nd_power_fit.lua` covers probabilists' Hermite Gauss/fit/ND val;
  `test_polynomial_module.lua` covers ascending power-basis basics;
  `test_polynomial_module_more.lua` covers ascending arithmetic/calculus;
  `test_polynomial_module_roots.lua` covers ascending roots/companion/trim;
  `test_polynomial_module_nd_fit.lua` covers ascending fit/conversion/ND val;
  `test_polynomial_module_nd_more.lua` covers ascending valnd/grid/vander ND;
  `test_polyval_nd_roots_slices.lua` covers polyval ND/fromroots and slice aliases;
  `test_minmax_iterable_aliases.lua` covers minmax/iterable/matvec aliases;
  `test_topk_dtype_aliases.lua` covers top_k and dtype metadata aliases;
  `test_error_compat.lua` covers error-state and buffer-size helpers;
  `test_fortran_busday.lua` covers F-layout and busday helpers;
  `test_busdaycalendar_compat_more.lua` covers busdaycalendar/errstate/sort_complex/einsum_path;
  `test_array_utils_memory.lua` covers array_utils/byte_bounds/memory-sharing;
  `test_format_io.lua` covers lib.format header inspection;
  `test_format_io_write.lua` covers lib.format descriptor/header writing;
  `test_random_state_format_more.lua` covers random state and format/npyio helpers;
  `test_numpyversion_utils.lua` covers NumpyVersion and string/introspection hooks;
  `test_io_compat_options.lua` covers IO compatibility options;
  `test_poly1d.lua` covers poly1d construction/arithmetic/calculus.

## [0.30.0] — 2026-12-15

### Added

- Support multiple shifts/axes in `roll`.
- Make `flip` reverse all axes when `axis` is omitted.
- Add `reflect_type = "odd"` to `pad`.
- Add per-axis mode tables to `pad`.
- Add callable modes to `pad`.
- Accept boolean masks in `delete`.
- Accept Lua tables and scalar indices in `take`.
- Accept array-like indices in `take_along_axis`/`put_along_axis`.
- Add `return_indices` to `setxor1d`.
- Add `numlua.slice` objects for `delete` and `insert`.
- Include the append position in `insert` slices.
- Accept negative destinations in `rollaxis`.
- Add `wrap`/`clip` modes to `ravel_multi_index`.
- Accept array-like `rtol`/`atol` in `isclose`/`allclose`.
- Add `frombuffer` for byte-sized, 16/32-bit integer, and floating dtypes.
- Add `tobytes` for the same dtypes.
- Add C/F order selection to `tobytes`.
- Accept array-like inputs in `broadcast_to`/`broadcast`/`broadcast_arrays`.
- Default `frombuffer` to `float64` and accept dtype spellings.
- Decode big-endian integer/float dtype spellings.
- Accept array-like inputs in `atleast_*`.
- Accept array-like inputs in reshape/ravel/squeeze/transpose/swapaxes.
- Accept array-like inputs in moveaxis.
- Accept array-like inputs in flip/fliplr/flipud/roll/rot90/rollaxis.
- Accept array-like inputs in tile/repeat/resize/diag/diagflat.
- Accept array-like inputs in tril/triu/diagonal/trace/compress.
- Accept array-like inputs in diff/cumsum/cumprod/sort/argsort.
- Accept array-like inputs in ediff1d/gradient/average/trapz/unwrap.
- Accept array-like inputs in sum/mean/prod/max/min.
- Accept array-like inputs in var/std/ptp/argmax/argmin.
- Accept array-like inputs in nan reductions.
- Accept array-like inputs in nanvar/nanstd/nancumsum/nancumprod/nanmedian.
- Accept array-like inputs in nanquantile/nanpercentile/iqr/cov/corrcoef.
- Accept array-like inputs in median/quantile/percentile/any/all.
- Accept array-like/table inputs in nonzero/search helpers.
- Accept array-like/table inputs in histogram/partition helpers.
- Accept array-like/table inputs in unique helpers.
- Accept numeric tables in unary ufuncs.
- Accept numeric tables in binary ufuncs.
- Accept numeric tables in comparison helpers.
- Accept numeric tables in logical ufuncs and where.
- Accept numeric tables in clip/nan_to_num/select.
- Accept numeric tables in concatenate/stack helpers.
- Accept array-like inputs in append/pad/delete/insert/put.
- Accept array-like inputs in split helpers.
- Accept array-like inputs in apply/histogram/trim/column_stack helpers.
- Accept numeric tables in index/string helpers.
- Accept array-like inputs in copy/shape helpers.
- Accept array-like inputs in enumerate/bits/extract helpers.
- Accept array-like inputs in unstack/window/nditer/msort/take.
- Accept array-like inputs in in-place/along-axis helpers.
- Accept array-like inputs in dtype/byte/math helpers.
- Accept array-like inputs in angle/log-add helpers.
- Accept array-like inputs in dot/matmul/inner/outer/vdot.
- Accept array-like inputs in norm/det/inv/solve/matrix_power.
- Accept array-like inputs in block/piecewise.
- Accept array-like inputs in copyto source/mask and svd/qr/svdvals.
- Accept array-like inputs in pinv/lstsq/matrix_rank/cond/multi_dot.
- Accept array-like inputs in norm/slogdet/lu_solve/tensorinv.
- Accept array-like inputs in tensorsolve/eigh/eigvalsh/cholesky/lu.
- Accept array-like inputs in save/tofile/savez/savetxt.
- Support binary mode in `fromstring` via `frombuffer`.
- Accept array-like prototypes/destinations in `*_like` and `copyto`.
- Accept array-like inputs in digitize/nextafter/spacing/i0.
- Accept array-like inputs in vecdot/choose/tensordot/einsum/cross.
- Add `fmod`/`fix` and real-only `real`/`imag`/`conj`.
- Add `around`/`rint`/`isreal`/`iscomplex`/`angle`.
- Add `amax`/`amin`/`product`/`cumproduct`/`round_` aliases.
- Add `ndim`/`size`/`itemsize`/`nbytes` and `sometrue`/`alltrue`.
- Add `where(condition)`, `ix_`, `finfo`/`iinfo`, `min_scalar_type`.
- Add cumulative aliases, `rank`/`alen`, and `asscalar`.

### Tests

- 1319 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_roll_multi.lua` covers multi-axis rolling;
  `test_flip_all.lua` covers whole-tensor flips;
  `test_pad_reflect_type.lua` covers odd reflection;
  `test_pad_mode_table.lua` covers per-axis pad modes;
  `test_pad_callable.lua` covers callable padding;
  `test_delete_mask.lua` covers boolean deletion masks;
  `test_take_table_indices.lua` covers array-like take indices;
  `test_along_axis_tables.lua` covers along-axis table indices;
  `test_setxor_indices.lua` covers setxor source indices;
  `test_delete_slice.lua` covers slice deletion;
  `test_insert_slice.lua` covers slice insertion;
  `test_insert_slice_append.lua` covers append-bound slices;
  `test_rollaxis_negative.lua` covers negative destinations;
  `test_ravel_mode.lua` covers coordinate modes;
  `test_isclose_tolerances.lua` covers array-like tolerances;
  `test_frombuffer.lua` covers byte buffer decoding;
  `test_frombuffer_int.lua` covers 16/32-bit buffer decoding;
  `test_frombuffer_float.lua` covers floating-point decoding;
  `test_frombuffer_dtype_aliases.lua` covers dtype defaults/aliases;
  `test_frombuffer_big_endian.lua` covers big-endian aliases;
  `test_tobytes.lua` covers byte encoding;
  `test_tobytes_order.lua` covers C/F encoding;
  `test_broadcast_arraylike.lua` covers array-like broadcast inputs;
  `test_broadcast_to_arraylike.lua` covers array-like broadcast_to inputs;
  `test_atleast_arraylike.lua` covers array-like atleast inputs;
  `test_shape_arraylike.lua` covers array-like shape inputs;
  `test_moveaxis_arraylike.lua` covers array-like moveaxis inputs;
  `test_flip_roll_arraylike.lua` covers array-like flip/roll inputs;
  `test_tile_repeat_arraylike.lua` covers array-like tile/repeat inputs;
  `test_diag_tri_arraylike.lua` covers array-like diagonal inputs;
  `test_sort_diff_arraylike.lua` covers array-like sorting/diff inputs;
  `test_stats_arraylike.lua` covers array-like stats inputs;
  `test_reductions_arraylike.lua` covers array-like reduction inputs;
  `test_reductions_more_arraylike.lua` covers var/std/ptp/arg inputs;
  `test_nan_reductions_arraylike.lua` covers array-like NaN reductions;
  `test_nan_more_arraylike.lua` covers array-like NaN variance/cum/median;
  `test_quantile_cov_arraylike.lua` covers array-like quantile/cov inputs;
  `test_median_logical_arraylike.lua` covers array-like median/logical inputs;
  `test_search_nonzero_arraylike.lua` covers array-like search inputs;
  `test_hist_partition_arraylike.lua` covers array-like histogram inputs;
  `test_unique_arraylike.lua` covers array-like unique inputs;
  `test_unary_arraylike.lua` covers array-like unary ufunc inputs;
  `test_binary_arraylike.lua` covers array-like binary ufunc inputs;
  `test_comparison_arraylike.lua` covers array-like comparison inputs;
  `test_logical_arraylike.lua` covers array-like logical/where inputs;
  `test_clip_select_arraylike.lua` covers array-like clip/select inputs;
  `test_join_arraylike.lua` covers array-like join inputs;
  `test_mutate_arraylike.lua` covers array-like mutation inputs;
  `test_split_arraylike.lua` covers array-like split inputs;
  `test_apply_misc_arraylike.lua` covers array-like apply/misc inputs;
  `test_indices_string_arraylike.lua` covers array-like index/string inputs;
  `test_copy_shape_arraylike.lua` covers array-like copy/shape inputs;
  `test_enum_bits_arraylike.lua` covers array-like enumerate/bits inputs;
  `test_view_enum_arraylike.lua` covers array-like view/enumeration inputs;
  `test_inplace_along_arraylike.lua` covers in-place/along-axis inputs;
  `test_dtype_bytes_arraylike.lua` covers dtype/byte/math inputs;
  `test_angle_log_arraylike.lua` covers angle/log-add inputs;
  `test_linalg_arraylike.lua` covers array-like linear algebra inputs;
  `test_linalg_core_arraylike.lua` covers norm/det/inv/solve/power inputs;
  `test_block_piecewise_arraylike.lua` covers block/piecewise inputs;
  `test_copyto_linalg_arraylike.lua` covers copyto/svd/qr inputs;
  `test_linalg_rest_arraylike.lua` covers remaining linalg inputs;
  `test_linalg_more_arraylike.lua` covers norm/det-factor inputs;
  `test_linalg_factor_arraylike.lua` covers factor/eigen inputs;
  `test_io_arraylike.lua` covers array-like I/O inputs;
  `test_fromstring.lua` covers binary/text fromstring parsing;
  `test_like_copyto_arraylike.lua` covers array-like like/copyto inputs;
  `test_adjacent_arraylike.lua` covers digitize/nextafter inputs;
  `test_product_more_arraylike.lua` covers vecdot/choose/einsum inputs;
  `test_real_fmod_arraylike.lua` covers fmod/fix/real/imag/conj;
  `test_round_real_arraylike.lua` covers around/rint/real predicates;
  `test_numpy_aliases.lua` covers NumPy reduction aliases;
  `test_shape_introspection.lua` covers shape/nbytes introspection;
  `test_misc_parity.lua` covers where/ix_/finfo helpers;
  `test_ndindex_aliases.lua` covers cumulative/rank/asscalar helpers.

## [0.29.0] — 2026-12-07

### Added

- `numlua.interp` accepts a cyclic `period` and wraps coordinates into the
  grid span.
- `numlua.sort`/`numlua.argsort` accept a `stable` flag that preserves tie
  order.
- Add `numlua.recfromcsv` and encoding options for `fromstring`/`fromregex`.
- Generalize `lexsort` to N-D keys and explicit axes.
- Accept negative `kth` positions in `partition`/`argpartition`.
- Add `sparse` support to `indices`.
- Generalize `fill_diagonal` to N-D tensors and optional wrapping.
- Honor `assume_unique` in the binary set helpers.
- Add `return_indices` to `intersect1d`/`setdiff1d`.
- Add `pad(..., mode="empty")`.
- Add `wrap`/`clip` modes to `take`.
- Add `wrap`/`clip` modes to `choose`.
- Support multiple insertion positions in `insert`.

### Tests

- 942 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_interp_period.lua` covers cyclic interpolation;
  `test_sort_stable.lua` covers stable sorting;
  `test_text_helpers.lua` covers recfromcsv and helper encoding;
  `test_lexsort_nd.lua` covers N-D lexsort axes;
  `test_partition_negative.lua` covers negative kth positions;
  `test_indices_sparse.lua` covers sparse coordinate grids;
  `test_fill_diagonal_nd.lua` covers N-D/wrapped diagonals;
  `test_set_assume_unique.lua` covers set-helper deduplication;
  `test_set_return_indices.lua` covers set source indices;
  `test_pad_empty.lua` covers uninitialized padding;
  `test_take_mode.lua` covers take index modes;
  `test_choose_mode.lua` covers choose index modes;
  `test_insert_multiple.lua` covers multiple insert positions.

## [0.28.0] — 2026-12-05

### Added

- `numlua.empty(...)` mirrors the allocation helpers but leaves its storage
  uninitialized; `numlua.array` and `numlua.asarray` accept `ndmin`, `copy`,
  and `order` (`"C"`, `"A"`, or `"K"`), rejecting Fortran order.
- `numlua.linspace` accepts `endpoint` and `retstep`, and `numlua.eye` accepts
  a rectangular `m` and a diagonal offset `k`.
- `numlua.astype` accepts `order`, `casting`, and `copy`; `numlua.copyto`
  accepts an explicit `casting` mode; and `numlua.count_nonzero` accepts
  `keepdims`.
- `numlua.array2string`, `numlua.array_str`, and `numlua.array_repr` accept
  `nanstr`/`infstr` and `floatmode`; `numlua.array_repr` adds a `dtype` suffix
  (`true`, `"auto"`, or `false`), and
  `numlua.format_float_positional`/`format_float_scientific` accept `unique`
  and `pad_left`/`pad_right`.
- Array formatting summarizes 2-D rows and columns with `threshold` and wraps
  flat and nested rows to `max_line_width`; recursive N-D summaries extend the
  same behavior to higher ranks.
- `numlua.unique_values`, `numlua.unique_counts`, `numlua.unique_inverse`, and
  `numlua.unique_all` add the NumPy 2.0 convenience forms, and
  `numlua.concat` aliases `concatenate`.
- `numlua.unique` and its wrappers accept `equal_nan`, collapsing NaNs in the
  flat form and NaN-containing slices in the axis form.
- `numlua.vecdot`, `numlua.unstack`, `numlua.sliding_window_view`,
  `numlua.broadcast`, and `numlua.nditer` add vector products, axis slices,
  window views, broadcast metadata, and flat iteration.
- `numlua.histogram` and `numlua.histogram_bin_edges` accept string bin
  estimators, and `numlua.histogram2d`/`numlua.histogramdd` accept one per
  axis.
- `numlua.random` gains `triangular`, `hypergeometric`, `zipf`, `wald`, and
  `vonmises`, plus `power`, `noncentral_chisquare`, `noncentral_f`,
  `random_integers`, and `tomaxint`.
- `numlua.random` adds the `random`/`ranf`/`sample` aliases, `bytes`, and
  `multivariate_hypergeometric`.
- `numlua.bitwise_invert`, `numlua.bitwise_left_shift`, and
  `numlua.bitwise_right_shift` alias the existing bitwise helpers;
  `numlua.bitwise_count` counts set bits, and `numlua.isdtype` checks
  NumPy-style dtype kinds.
- `numlua.linalg.norm` and `numlua.linalg.vector_norm` accept axis tables,
  `numlua.linalg.matrix_norm` accepts `keepdims`, `numlua.linalg.tensorsolve`
  accepts an `axes` permutation, and `numlua.linalg.tensorinv` accepts
  negative `ind` values.
- `numlua.linalg.matrix_norm` accepts an axis pair and preserves the selected
  axes with `keepdims`.
- `.npy` `save` accepts `allow_pickle`/`fix_imports`, and `load` accepts
  `allow_pickle`/`max_header_size` while rejecting `mmap_mode`.
- `.npz` `savez`/`savez_compressed` accept the same compatibility flags, and
  `loadz`/`load` forward the member options.
- Text I/O accepts an `encoding` compatibility option, and `genfromtxt` adds
  `skiprows` and `autostrip`; `ndfromtxt` and `recfromtxt` alias `genfromtxt`.

### Changed

- `numlua.sliding_window_view` now accepts N-D window and axis tables,
  defaulting to trailing axes, instead of only 1-D windows.
- `numlua.nditer` accepts `order`/`multi_index` options and returns a reset
  function; `numlua.broadcast` exposes `iter`/`reset` alongside its shape
  metadata.
- `numlua.linalg.norm` applies matrix orders when `dim` is a two-axis table;
  `numlua.linalg.vector_norm` flattens axis tables instead of forwarding them
  to `norm`.
- `genfromtxt` with `names = true` now consumes the first non-comment row as
  the header instead of generating `f0`, `f1`, ... names; header labels are
  sanitized with `deletechars`/`replace_space`.

### Tests

- 877 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`;
  `test_random8.lua` covers triangular/hypergeometric/zipf/wald/vonmises;
  `test_creation_options.lua` covers empty/ndmin/copy/order;
  `test_random9.lua` covers power/noncentral/integer random helpers;
  `test_cast_options.lua` covers astype/copyto casting and count keepdims;
  `test_formatting_special.lua` covers nan/inf strings and float modes;
  `test_unique_api.lua` covers the unique_* wrappers and concat;
  `test_array_api2.lua` covers vecdot/unstack/window/broadcast/nditer;
  `test_histogram_bins.lua` covers string bin estimators;
  `test_random10.lua` covers aliases/bytes/multivariate hypergeometric;
  `test_space_eye.lua` covers linspace/eye options;
  `test_bitwise_aliases.lua` covers bitwise aliases/count and isdtype;
  `test_format_float_options.lua` covers unique/padding formatters;
  `test_histogram_nd_bins.lua` covers N-D string bin estimators;
  `test_formatting_twod.lua` covers 2-D summaries and nested wrapping;
  `test_window_nd.lua` covers N-D sliding windows;
  `test_iterators.lua` covers nditer/broadcast iterators;
  `test_linalg_options.lua` covers axis norms and linalg options;
  `test_matrix_norm_axis.lua` covers matrix_norm axis pairs;
  `test_norm_matrix_axis.lua` covers norm matrix axis semantics;
  `test_formatting_nd.lua` covers recursive N-D summaries;
  `test_npy_options.lua` covers save/load compatibility options;
  `test_npz_options.lua` covers npz compatibility options;
  `test_text_options.lua` covers text encoding and genfromtxt options;
  `test_genfromtxt_header.lua` covers header names/sanitization and aliases;
  `test_array_repr.lua` covers dtype suffix options;
  `test_unique_equal_nan.lua` covers NaN collapsing in unique and its inverse
  mapping.

## 0.27.0 — 2026-12-02

### Added

- `numlua.broadcast_shapes(...)` exposes right-aligned shape arithmetic as a
  Lua-table helper without allocating a tensor.
- `numlua.diff` accepts optional `prepend`/`append` values, and
  `numlua.ediff1d` flattens, differences, and optionally adds begin/end values.
- `numlua.average(t[, axis[, weights[, returned]]])` adds weighted means with
  1-D or full-shape weights and an optional sum-of-weights result.
- `numlua.nanargmin` and `numlua.nanargmax` ignore NaNs along an axis and raise
  on all-NaN slices.
- `loadtxt`/`genfromtxt` now keep configured comment markers inside quoted
  fields; comment stripping is quote-aware when `quotechar` is set.
- `numlua.polyval` and `numlua.polyfit` add descending-degree polynomial
  evaluation and SVD least-squares fitting.
- `numlua.cov` and `numlua.corrcoef` add sample covariance/correlation
  matrices with `rowvar`, optional `y`, and `ddof` support.
- `numlua.histogram` and `numlua.histogram_bin_edges` add weighted/density
  histograms with integer or explicit edges.
- `numlua.ravel_multi_index` and `numlua.unravel_index` convert between
  1-based coordinates and flat indices in C or Fortran order.
- `numlua.isposinf`, `numlua.isneginf`, `numlua.hypot`, `numlua.remainder`,
  and the `numlua.mod` alias extend the elementwise surface.
- `numlua.partition` and `numlua.argpartition` add kth-position sorting helpers.
- `numlua.indices`, `numlua.diag_indices`, `numlua.tril_indices`, and
  `numlua.triu_indices` add 1-based index-grid constructors.
- `numlua.gradient` accepts `{ edge_order = 2 }` for second-order edge
  differences.
- `numlua.take` and `numlua.take_along_axis` resolve negative indices from the
  end of the axis.
- `numlua.digitize` returns 1-based bin/insertion positions for a sorted bins
  tensor.
- `numlua.vstack`, `numlua.hstack`, `numlua.dstack`, `numlua.column_stack`, and
  `numlua.row_stack` add NumPy stacking wrappers; `numlua.append` adds
  flattened or axis-aligned concatenation.
- `numlua.rollaxis` and `numlua.msort` add NumPy layout/sort aliases.
- `numlua.piecewise` adds conditional callback/constant evaluation.
- The `.npz` writers now emit ZIP64 archives automatically when classic
  entry-count, member-size, or offset fields overflow.
- `numlua.searchsorted` accepts a 1-based `sorter` permutation.
- `numlua.put_along_axis` adds per-slice in-place assignment, and
  `numlua.delete` adds index removal.
- `numlua.nanmedian` adds a NaN-aware median with axis/keepdims support.
- `numlua.diag_indices_from`, `numlua.tril_indices_from`, and
  `numlua.triu_indices_from` derive coordinate vectors from input shapes.
- `numlua.unique` accepts `{ axis = ... }` and deduplicates slices with
  optional index/inverse/count results.
- `numlua.insert` adds scalar-position insertion, `numlua.choose` adds
  index-based choice selection, and `numlua.extract`/`numlua.trim_zeros` add
  flattened selection and edge trimming.
- `numlua.nanquantile` and `numlua.nanpercentile` add NaN-aware quantiles.
- `numlua.histogram2d` adds two-sample histograms.
- `numlua.fromiter` adds iterator-backed 1-D construction.
- `numlua.packbits`/`numlua.unpackbits` add bit packing, and
  `numlua.mask_indices` adds callback-derived mask coordinates.
- `numlua.polyadd`/`polysub`/`polymul`/`polydiv` add polynomial arithmetic;
  `numlua.polyder`/`polyint` add polynomial calculus.
- `numlua.deg2rad`/`radians`/`rad2deg`/`degrees`, `numlua.sinc`, and
  `numlua.heaviside` extend the elementwise surface.
- `numlua.iqr` adds the interquartile range.
- `numlua.intersect1d`/`union1d`/`setdiff1d`/`setxor1d` add set operations,
  and `numlua.isin`/`in1d` add membership masks.
- `numlua.poly` builds coefficients from roots.
- `numlua.fromstring` parses numeric text into a 1-D tensor.
- `numlua.quantile`/`numlua.percentile` accept lower/higher/midpoint/nearest
  interpolation methods.
- `numlua.mgrid`/`numlua.ogrid` add coordinate grids and `numlua.ndindex` adds
  a C-order coordinate iterator.
- `numlua.block` assembles nested rows of 2-D tiles.
- `numlua.histogramdd` adds N-dimensional histograms.
- `genfromtxt` accepts `invalid_raise = false` to skip malformed rows.
- `numlua.linalg.vdot`/`multi_dot`/`matrix_rank`/`slogdet` and
  `numlua.linalg.kron` extend the linear-algebra surface.
- `numlua.linalg.cholesky`, `eigh`/`eigvalsh`, `matrix_power`, and `cond` add
  factorization, symmetric eigenvalues, powers, and condition numbers.
- `numlua.tensordot` adds flexible axis contractions.
- `numlua.ndenumerate` adds coordinate/value iteration.
- `numlua.binary_repr` adds binary integer formatting.
- `numlua.copyto` and `numlua.putmask` add in-place assignment helpers.
- `numlua.base_repr` adds integer formatting in bases 2..36.
- `numlua.vectorize` adds broadcasted scalar-callback wrappers.
- `numlua.linalg.lu`, `svdvals`, and `vector_norm` extend linear algebra.
- `numlua.array2string`/`numlua.array_str` add simple tensor formatting.
- `numlua.fromregex` adds Lua-pattern text extraction.
- `numlua.linalg.lu_solve` solves from existing LU factors.
- `numlua.isrealobj`/`iscomplexobj`/`isscalar`/`isfortran` add type predicates.
- `numlua.nanquantile`/`nanpercentile` accept interpolation methods.
- `numlua.copy` and `numlua.ascontiguousarray` add copy/contiguity helpers.
- `numlua.load` auto-detects `.npz`/ZIP paths and returns a member table.
- `numlua.linalg.tensorinv` and `tensorsolve` add reshaped tensor systems.
- `numlua.einsum` adds one/two-operand letter-subscript contractions.
- Batched `linalg.inv`/`det`/`slogdet` support leading matrix-stack axes.
- Batched `linalg.cholesky`/`eigh`/`eigvalsh` support stacked matrices.
- Batched `linalg.svd`/`svdvals` preserve leading dimensions.
- Batched `linalg.matrix_power` and `linalg.lu` support matrix stacks.
- Batched `linalg.solve`, `qr`, and `lu_solve` handle stacked systems.
- Batched `linalg.cond` and `matrix_rank` compute per-matrix results.
- Batched `linalg.pinv`, `lstsq`, and `matrix_norm` support matrix stacks.
- `numlua.array_repr` wraps formatted tensors in `array(...)`.
- `numlua.issubdtype`/`issubclass_` classify dtype names and groups.
- `numlua.place` and `numlua.fill_diagonal` add mutation helpers.
- `numlua.copyto` accepts an optional `where` mask.
- `numlua.typename`, `obj2sctype`, `sctype2char`, and `common_type` add dtype
  character utilities.
- `numlua.set_printoptions`/`get_printoptions` manage global formatting defaults.
- `packbits`/`unpackbits` accept an `axis`.
- `linalg.multi_dot` accepts aligned matrix batches.
- `genfromtxt` supports `names` for named column tables.
- `fromregex` accepts a dtype table for multiple capture groups.
- Add `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert`/`bitwise_not`,
  and `left_shift`/`right_shift` for supported integer/bool dtypes.
- Add `issctype`, `issubsctype`, `maximum_sctype`, `mintypecode`, and
  `find_common_type` dtype introspection helpers.
- Add `expm1`, `logaddexp`, `logaddexp2`, `cbrt`, `copysign`, and `ldexp`
  transcendental ufuncs.
- Add `tan`, inverse trig aliases, `atan2`/`arctan2`, `sinh`, and `cosh`.
- Add `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh`, `modf`, and `frexp`.
- Add `fmin`/`fmax`, `signbit`, `divmod`, and `gcd`/`lcm`.
- Add `convolve`/`correlate`, `i0`, and `nextafter`/`spacing`.
- Expand printing with threshold/edgeitems, flat wrapping, sign, and scoped
  `printoptions`.
- Add `lexsort`, `fromfunction`, `frompyfunc`, excluded args, and multi-output
  `vectorize`.
- Add `numlua.random.seed/rand/randn/uniform/randint`.
- Add `random.normal/binomial/choice/shuffle/permutation`.
- Add `random.standard_normal/random_sample/exponential/poisson/geometric`.
- Add `random.gamma/standard_gamma/beta/chisquare/standard_exponential`.
- Add `random.logistic/laplace/rayleigh/dirichlet/multinomial`.
- Add `random.pareto/weibull/lognormal/gumbel/standard_cauchy`.
- Add `iinfo`/`finfo`, casting modes for `can_cast`, and vectorized
  `nextafter`/`spacing` for float64 tensors.
- Add `linalg.matmul/matvec/vecmat`, `matrix_transpose`, and `permute_dims`.
- Add `polyfit` weights/rcond/full/cov and `cov` fweights/aweights.
- Add `random.standard_t/f/negative_binomial/logseries/multivariate_normal`.
- Add float formatting helpers and custom array formatters.

### Tests

- 746 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_broadcast_shapes.lua` covers right alignment, zero-size axes, and shape
  validation; `test_diff_edges.lua` covers prepend/append ranks, N-D axes,
  `ediff1d`, and errors; `test_average.lua` covers unweighted/weighted/returned
  forms and validation; `test_nan_arg.lua` covers NaN skipping, axes,
  all-NaN errors, and integer aliases; `test_quotechar.lua` adds quoted
  comment-marker coverage; `test_polynomial.lua` covers polyval/polyfit and
  validation; `test_cov.lua` covers covariance/correlation forms and errors;
  `test_histogram.lua` covers edges, counts, weights, density, and errors;
  `test_index_conversion.lua` covers C/F order and bounds; `test_ufunc_more.lua`
  covers signed-infinity predicates, hypot, remainder, and mod;
  `test_partition.lua` covers partition/argpartition contracts and errors;
  `test_indices.lua` covers coordinate grids, diagonal/triangular indices, and
  validation; `test_gradient_edge2.lua` covers uniform/non-uniform and 2-D
  second-order edges; `test_negative_indices.lua` covers negative take and
  take_along_axis indices; `test_digitize.lua` covers left/right bin positions,
  shapes, and errors; `test_set_ops.lua` covers set results and validation;
  `test_isin.lua` covers shaped/flat membership masks; `test_poly_roots.lua`
  covers coefficient construction; `test_fromstring.lua` covers separators,
  multiline/count/bool parsing, and errors; `test_quantile_methods.lua` covers
  all interpolation modes and axis/table forms; `test_mgrid.lua` covers
  dense/sparse grids and validation; `test_ndindex.lua` covers C-order
  iteration; `test_block.lua` covers nested/single-row tiles;
  `test_histogramdd.lua` covers 2-D samples, weights, density, and errors;
  `test_genfromtxt_invalid.lua` covers invalid-row skipping and option
  validation; `test_linalg_extra.lua` covers vdot/multi_dot/matrix_rank/
  slogdet/kron and their validation; `test_linalg_more.lua` covers Cholesky,
  symmetric eigenvalues, powers, condition numbers, and errors;
  `test_tensordot.lua` covers contractions and validation;
  `test_ndenumerate.lua` covers coordinate/value iteration;
  `test_binary_repr.lua` covers formatting and width errors;
  `test_copyto_putmask.lua` covers broadcast assignment and masks;
  `test_base_repr.lua` covers base formatting; `test_vectorize.lua` covers
  broadcasted callbacks and inference; `test_linalg_lu.lua` covers LU,
  singular values, and vector norms; `test_nanquantile_methods.lua` covers
  NaN-aware interpolation; `test_array2string.lua` covers formatting;
  `test_fromregex.lua` covers pattern extraction; `test_linalg_lu_solve.lua`
  covers factor-based solves; `test_array_predicates.lua` covers predicates;
  `test_copy_contiguous.lua` covers copy/contiguity; `test_load_npz.lua`
  covers auto-detected archives; `test_tensorinv.lua`/`test_tensorsolve.lua`
  cover reshaped systems; `test_einsum.lua` covers contractions and errors;
  `test_batched_linalg.lua` covers batch inv/det/slogdet, Cholesky/eigh,
  SVD/svdvals, matrix_power, LU, and validation; `test_batched_linalg2.lua`
  covers batched solve/QR/cond/matrix_rank/LU-solve;
  `test_batched_linalg3.lua` covers batched pinv/lstsq/matrix_norm;
  `test_array_repr.lua` covers array_repr; `test_issubdtype.lua` covers dtype
  groups and validation; `test_place_fill.lua` covers place/fill_diagonal and
  masked copyto; `test_dtype_utils.lua` covers type characters and common
  dtype promotion; `test_printoptions.lua` covers global formatting;
  `test_packbits_axis.lua` covers axis packing; `test_multi_dot_batch.lua`
  covers batched chains; `test_genfromtxt_names.lua` covers named columns;
  `test_fromregex_multi.lua` covers multiple captures; `test_bitwise.lua`
  covers integer/bool bitwise operations and shifts; `test_dtype_meta.lua`
  covers the additional dtype introspection helpers; `test_extra_ufuncs.lua`
  covers the new transcendental ufuncs; `test_trig_extra.lua` covers the
  additional trigonometric and hyperbolic functions; `test_extra_math2.lua`
  covers base-2/10, inverse hyperbolic, modf, and frexp;
  `test_misc_ufuncs.lua` covers fmin/fmax, signbit, divmod, gcd, and lcm;
  `test_convolve_i0.lua` covers convolution/correlation, i0, and
  nextafter/spacing; `test_printoptions2.lua` covers expanded formatting and
  scoped options; `test_vectorize_extra.lua` covers lexsort/fromfunction/
  frompyfunc and extended vectorize; `test_random.lua` covers seeded random
  generation, shapes, ranges, dtypes, and validation; `test_random2.lua`
  covers normal/binomial sampling, choice, shuffle, and permutation;
  `test_random3.lua` covers the additional distributions; `test_random4.lua`
  covers gamma/beta/chisquare/standard_exponential; `test_random5.lua` covers
  logistic/laplace/rayleigh/dirichlet/multinomial; `test_random6.lua` covers
  pareto/weibull/lognormal/gumbel/standard_cauchy;
  `test_dtype_info_adjacent.lua` covers iinfo/finfo, casting modes, and
  vectorized adjacent-double helpers; `test_linalg_aliases.lua` covers
  matmul/matvec/vecmat and transpose aliases;
  `test_polyfit_cov_weights.lua` covers weighted fits, rank/full/covariance, and
  weighted covariance; `test_random7.lua` covers t/f/negative-binomial/
  logseries/multivariate-normal sampling; `test_formatting_float.lua` covers
  float formatting and custom formatters.

## 0.26.0 — 2026-11-24

### Added

- Elementwise ufuncs `isinf`, `isfinite`, `sign`, `floor`, `ceil`, `trunc`,
  `round`, `reciprocal`, `log1p`, `logical_and`, `logical_or`, `logical_xor`,
  and `logical_not`. Logical ufuncs accept booleans, numbers, or tensors and
  return `bool` tensors.
- NaN helpers `nan_to_num`, `nancumsum`, and `nancumprod`; cumulative variants
  treat NaN as the sum/product identity and preserve floating dtypes.
- `numlua.unwrap(t[, discont[, axis[, period]]])` removes phase jumps along a
  1-based axis with configurable period and discontinuity threshold.
- `numlua.interp(x, xp, fp[, left[, right]])` provides linear interpolation
  over a strictly increasing 1-D grid and preserves the shape of `x`.
- Boolean text I/O: `savetxt` writes `True`/`False` (or `1`/`0` through a
  custom `fmt`), while `loadtxt` and `genfromtxt` accept `dtype = "bool"`,
  boolean spellings, numeric truth values, converters, and missing/filling
  values.

### Changed

- Text dtype validation now accepts `bool` for all three text functions;
  missing bool fields default to false.
- `numlua.round` follows ATen's round-half-to-even behavior and is documented
  with the other rounding ufuncs.

### Tests

- 421 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_ufunc_extras.lua` covers predicates, rounding, reciprocal/log1p, and
  logical broadcasting; `test_nan_utils.lua` covers replacement values,
  cumulative NaN behavior, axes, and dtypes; `test_unwrap.lua` covers jumps,
  custom periods/discontinuities, axes, promotion, and errors;
  `test_interp.lua` covers scalar/vector/shape handling, out-of-range values,
  NaN coordinates, float64 output, and grid validation; `test_bool_text.lua`
  covers True/False and numeric spellings, custom formats, converters,
  `genfromtxt` fills, and invalid fields.

## 0.25.0 — 2026-11-24

### Added

- `numlua.dot` now follows NumPy's shape rules for vector, matrix, and batched
  products instead of requiring two 1-D operands.
- `numlua.inner` sums over the last axis of both operands, `numlua.outer`
  flattens both operands before forming the product, and `numlua.cross`
  computes 3-vector cross products over a 1-based axis with ATen batch
  broadcasting.
- `numlua.trapezoid` and its `numlua.trapz` alias integrate along one axis
  with uniform `dx` or coordinate arrays, matching `np.trapezoid`.
- `numlua.loadtxt` and `numlua.genfromtxt` accept a single-character
  `quotechar`; quoted fields may contain delimiters and whitespace, and a
  doubled quote character escapes itself.

### Changed

- `numlua.dot` now delegates to ATen matmul for all supported ranks, so mixed
  integer/floating operands follow ATen's matmul dtype checks.
- `numlua.cross` rejects operands with different ranks and supports only
  3-component vectors, matching the ATen kernel.

### Tests

- 397 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_dot.lua` covers vector/matrix/N-D shapes, dtypes, non-contiguous
  inputs, and errors; `test_inner_outer.lua` covers last-axis sums, empty axes,
  flattening, dtypes, and errors; `test_cross.lua` covers axes, batches,
  broadcasting, dtypes, and errors; `test_trapezoid.lua` covers uniform and
  coordinate spacing, axes, empty intervals, dtypes, and errors;
  `test_quotechar.lua` covers quoted CSV/whitespace fields, escaped quotes,
  embedded delimiters, `genfromtxt`, and malformed input.

## 0.24.0 — 2026-11-24

### Added

- `numlua.prod(t[, axis[, keepdims]])` delegates the product reduction to
  luatorch/ATen, including the empty-reduction identity of `1`, and
  `numlua.nanprod` treats NaN as the multiplicative identity so all-NaN slices
  return `1`.
- `numlua.ptp(t[, axis[, keepdims]])` returns `max - min` over the selected
  axis; bool input is cast to `int64` so the subtraction is defined.
- `numlua.logspace(start, stop[, num[, base[, opts]]])` and
  `numlua.geomspace(start, stop[, num[, opts]])` build logarithmically spaced
  sequences, with `endpoint`/`dtype` options and NumPy-compatible negative-sign
  handling for `geomspace`.
- `numlua.identity(n[, opts])`, `numlua.tri(N[, M[, k[, opts]]])`, and
  `numlua.vander(x[, N[, increasing]])` cover the remaining common NumPy
  constructors; `tri` and `vander` preserve dtype and materialize their result.
- `numlua.compress(condition, t[, axis])` now supports axis-aligned selection,
  numeric condition truth testing, and NumPy's short-condition prefix rule in
  both flattened and axis modes.
- `numlua.loadz` now reads ZIP64 archives, including ZIP64 central/local extra
  fields and the ZIP64 end-of-central-directory record and locator. Writer
  output remains ZIP32-only.

### Changed

- `numlua.compress` accepts Lua tables and numeric conditions and rejects a
  condition longer than the selected input/axis with a clear error. Axis
  conditions must be 1-D.

### Tests

- 373 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_product_ptp.lua` covers axis/keepdims, dtype, empty, and NaN cases;
  `test_logspace.lua` covers base/endpoint/dtype, signed `geomspace`, and
  validation; `test_vander_tri.lua` covers constructor overloads and errors;
  `test_compress_axis.lua` covers flat/axis selection, prefixes, empty
  conditions, and ownership; `test_zip64.lua` builds ZIP64 fixtures in Lua and
  covers extra fields, large members, and corrupt/missing records.

## 0.23.0 — 2026-11-24

### Added

- `numlua.var(t[, axis[, keepdims[, ddof]]])` and `numlua.std(...)` implement
  NumPy's population variance/standard deviation default (`ddof = 0`), accept
  any finite `ddof`, and preserve floating dtypes while promoting integer/bool
  input to `float64`.
- NaN-aware reductions `numlua.nansum`, `numlua.nanmean`, `numlua.nanmin`,
  `numlua.nanmax`, `numlua.nanvar`, and `numlua.nanstd` ignore NaNs along an
  optional 1-based axis, treat NaN as zero for `nansum`, and return NaN for
  slices with no valid values.
- `numlua.meshgrid(x1, x2, ...[, opts])` builds coordinate grids from 1-D
  tensors or Lua tables with NumPy's `indexing = "xy"`/`"ij"`, `sparse`, and
  `copy` options; each grid keeps its input dtype and materializes independent
  storage by default.
- `numlua.gradient(t[, spacing[, axis]])` computes NumPy-style first-order edge
  and central interior differences with uniform, coordinate, or per-axis
  spacing, returning one tensor per selected axis.
- `numlua.genfromtxt(path_or_file[, options])` extends the numeric text reader
  with `skip_header`/`skip_footer`, `missing_values`, `filling_values`, and
  `max_rows`, while keeping `usecols`, converters, `unpack`, `ndmin`, handle
  ownership, and the existing squeeze rules. Missing floats default to NaN and
  missing integers to zero; converters take precedence over missing markers.

### Changed

- Shared text-reader validation helpers now carry the calling function name, so
  `genfromtxt` errors consistently use a `numlua.genfromtxt:` prefix instead of
  inheriting `loadtxt` messages. Existing `loadtxt` behavior is unchanged.
- Release metadata, the README, API reference, and runnable example cover the
  new statistics, meshgrid, gradient, and missing-value text features.
- No runtime dependency was added; all new work delegates to luatorch or uses
  only the Lua standard library.

### Tests

- 346 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_statistics.lua` covers ddof, axis/keepdims, and dtype promotion;
  `test_nan_reductions.lua` covers all-NaN slices, axis reductions, and integer
  aliases; `test_meshgrid.lua` covers `xy`/`ij`, sparse/copy, three-input
  ordering, and errors; `test_gradient.lua` covers edges, uniform/coordinate
  spacing, axis tables, promotion, and errors; `test_genfromtxt.lua` covers
  headers/footers, missing/filling forms, converters, usecols, handles, empty
  input, and error paths.

## 0.22.0 — 2026-11-23

### Added

- `numlua.rot90(t[, k[, axes]])` rotates in the plane of two 1-based axes,
  reducing `k` modulo four; `numlua.fliplr` and `numlua.flipud` reverse the
  column and row axes. All three preserve dtype (`bool` included); `rot90`
  materializes its result except for `k = 0`, which returns the input.
- `numlua.diagonal(t[, offset[, axis1[, axis2]]])` extracts a diagonal over any
  two axes and appends it after the batch dimensions, and
  `numlua.trace(t[, offset[, axis1[, axis2]]])` sums that diagonal while
  keeping batch axes. Non-empty numeric diagonals are writable views; bool
  diagonals are materialized through `uint8`.
- `numlua.zeros_like`, `numlua.ones_like`, `numlua.empty_like`, and
  `numlua.full_like` inherit a prototype's shape and dtype and accept `dtype`
  and NumPy 2.x-style `shape` overrides, including 0-D results. `empty_like`
  leaves storage uninitialized; `full_like` requires a numeric fill value.
- `numlua.savez`, `numlua.savez_compressed`, and `numlua.loadz` accept an
  already-open Lua file handle as well as a path. Caller-owned handles are used
  at their current position and are never closed; `loadz` reads to EOF.
- `numlua.fromfile` and `numlua.tofile` support NumPy-style text mode through a
  non-empty `sep`. `fromfile` parses float `nan`/`inf` spellings, truncates
  numeric integer fields toward zero, and accepts `True`/`False`/`1`/`0` for
  bool; `tofile` writes values joined by `sep` with a trailing newline and
  accepts a printf-style `format`.

### Changed

- The release metadata, README, API reference, and runnable example cover the
  new rotation, diagonal, `*_like`, `.npz` handle, and raw text-mode behavior.
- `.npz` and raw text I/O now document their handle ownership and EOF rules;
  the previous `sep`-is-binary-only restriction is gone.
- No runtime dependency was added; all new work delegates to luatorch or uses
  only the Lua standard library.

### Tests

- 315 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_rotate.lua` covers quarter turns, negative/reduced `k`, explicit axes,
  dtypes, materialization, and rank errors; `test_diagonal.lua` covers offsets,
  axis pairs, batch and empty shapes, bool input, trace shapes, and errors;
  `test_like.lua` covers dtype/shape overrides, 0-D and non-contiguous
  prototypes, independence, and invalid options; `test_npz_handles.lua` covers
  stored/deflate handle round-trips, offsets, compressed fallback, and failure
  ownership; `test_raw_text.lua` covers every dtype, separators, formats,
  count/offset, parsing, handles, and error paths.

## 0.21.0 — 2026-11-23

### Added

- `numlua.split`, `numlua.array_split`, `numlua.hsplit`, `numlua.vsplit`, and
  `numlua.dsplit` split tensors along a 1-based axis. Integer sections require
  an even division for `split` and distribute the remainder for
  `array_split`; boundary tables are 1-based, accept negative and clamped
  positions, and return views. `hsplit`/`vsplit`/`dsplit` use NumPy's
  column/row/depth axes and rank requirements.
- `numlua.diag`, `numlua.diagflat`, `numlua.tril`, and `numlua.triu` cover
  NumPy's diagonal constructors/extractors and triangular masks. Offsets are
  positive above and negative below the main diagonal; N-D triangular helpers
  operate on the last two axes, and all four preserve dtype including `bool`.
- `numlua.isclose`, `numlua.allclose`, `numlua.array_equal`, and
  `numlua.array_equiv` implement NumPy's closeness and equality predicates,
  including `rtol`/`atol` defaults, broadcasting, infinity handling, and
  optional NaN equality. `allclose`, `array_equal`, and `array_equiv` return
  Lua booleans.
- `numlua.fromfile` and `numlua.tofile` provide NumPy-style raw binary I/O for
  every supported dtype. `fromfile` accepts `dtype` (default `"float64"`),
  `count`, and byte `offset`, reads paths or open handles, and `tofile` writes
  C-order little-endian payloads. Raw files carry no metadata, so reading
  requires the matching dtype.
- `numlua.loadtxt` and `numlua.savetxt` now accept an already-open Lua file
  handle as well as a path. Caller-owned handles are used at their current
  position and are never closed, including on write failure.

### Changed

- The release metadata, README, API reference, and runnable example cover the
  new split, diagonal, closeness, raw-binary, and text-handle behavior.
- `hsplit` rejects 0-D input explicitly, and `diag` handles empty bool vectors.
- No runtime dependency was added; all new work delegates to luatorch or uses
  only the Lua standard library and LuaJIT FFI for raw buffers.

### Tests

- 292 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_split.lua` covers even/uneven sections, 1-based/negative/clamped
  boundaries, empty axes, and rank errors; `test_diag.lua` covers vector
  construction, matrix extraction, offsets, N-D and bool triangular masks, and
  independence; `test_close.lua` covers tolerances, infinities, NaN,
  broadcasting, and equality shapes; `test_raw_io.lua` covers every dtype,
  count/offset windows, C-order writes, sequential handles, truncation, and
  option errors; `test_txt_handles.lua` covers handle round-trips, current
  positions, empty input, closed handles, and write-failure ownership.

## 0.20.0 — 2026-11-23

### Added

- `numlua.sort(t[, axis[, descending]])`, the value-returning counterpart to
  `argsort`. The last axis is the default, negative axes are accepted, and the
  optional `descending` flag matches `argsort`'s numlua extension.
- `numlua.unique(t[, options])`, matching `np.unique` without `axis`: the input
  is flattened in C order and sorted unique values are returned. The
  `return_index`, `return_inverse`, and `return_counts` boolean options append
  results in NumPy's order, using 1-based first-occurrence/inverse indices.
- `numlua.nonzero(t)` returns one 1-based C-order coordinate tensor per input
  axis, and `numlua.argwhere(t)` returns the same coordinates as an
  `(N, ndim)` `int64` matrix. Both reject 0-D input; `flatnonzero` remains the
  flat/0-D helper.
- `numlua.loadtxt(..., { converters = ... })` accepts a single function for all
  physical columns or a table of 1-based physical column numbers to functions.
  Converters receive the raw field string, run before the numeric parser, must
  return a Lua number, and are validated with line/column errors.
- `numlua.save` and `numlua.load` now accept an already-open Lua file handle as
  well as a path. Caller-owned handles are used at their current position and
  are never closed; `load` can read consecutive arrays from one handle.

### Changed

- The release metadata, README, API reference, and runnable example cover the
  new sorting, set, coordinate, converter, and file-handle behavior.
- No runtime dependency was added; all new work delegates to luatorch or uses
  only the Lua standard library.

### Tests

- 259 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_numpy_helpers.lua` covers sort axes/descending/independence, unique
  result ordering/0-D/empty/non-contiguous inputs, and nonzero/argwhere
  coordinate shapes and errors; `test_txt.lua` covers converter dispatch,
  physical `usecols` interaction, early stopping, and failures;
  `test_npy_handles.lua` covers handle round-trips, sequential arrays, path
  compatibility, closed handles, and write-failure ownership.

## 0.19.0 — 2026-11-22

### Added

- `numlua.loadtxt(..., { skiprows = n, max_rows = m })`, matching the
  corresponding NumPy options: `skiprows` counts physical lines including
  comments and blanks, `max_rows` counts data rows after the skip, and rows
  beyond the limit are not parsed.
- `numlua.loadtxt(..., { usecols = ..., unpack = ... })`. `usecols` accepts a
  single 1-based column or a table of columns, preserves the requested order
  and duplicates, accepts negative columns (`-1` is the last), and converts
  only the selected fields. `unpack = true` transposes a 2-D result after
  squeezing/`ndmin`, following NumPy.
- `numlua.loadtxt(..., { ndmin = 0|1|2 })`. `ndmin = 2` keeps the physical
  row/column shape, so one-row and one-column files become `(1, N)` and
  `(N, 1)` instead of 1-D vectors; empty input becomes `(0, 1)` and is
  transposed when `unpack` is also set.
- `numlua.savetxt(..., { header = ..., footer = ..., comments = ...,
  newline = ... })`, following `np.savetxt`. Header/footer lines are
  comment-prefixed (default `"# "`), multi-line values are prefixed per line,
  and `newline` applies to data and annotations. Existing output is unchanged
  when these options are omitted.
- `numlua.savetxt` accepts a `fmt` table with one format string or function per
  column, in addition to the existing single string/function form.

### Changed

- `numlua.loadtxt` now validates `skiprows`, `max_rows`, `usecols`, `unpack`,
  and `ndmin` with `numlua.loadtxt:` errors instead of forwarding Lua type or
  arithmetic failures.
- `numlua.savetxt` validates `header`, `footer`, `comments`, `newline`, and
  per-column `fmt` tables before opening the output file.

### Tests

- 237 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_txt.lua` covers physical-line skipping, data-row limits and early
  stop, 1-based/negative/duplicate `usecols`, unused malformed fields,
  `unpack` on 1-D/2-D/empty input, every `ndmin` mode, header/footer/comment
  framing, custom newlines, per-column format tables, empty/zero-column
  output, and the validation error paths.

## 0.18.0 — 2026-11-22

### Added

- `numlua.apply_over_axes(func, t, axes[, ...])`, matching
  `np.apply_over_axes` for Lua callbacks. `axes` is a 1-based axis or a table
  of axes (negative axes accepted, repeats allowed), applied in order to the
  current value; `func` receives the current tensor, the normalized 1-based
  axis, and any extra positional arguments. A callback result that keeps the
  input rank is used unchanged (so keepdims-style reductions and same-shape
  callbacks such as `cumsum` work), while a result that drops one dimension is
  re-expanded with a size-1 axis at the same position. Any other rank change
  raises a `numlua.apply_over_axes:` error, and 0-D input is rejected because
  it has no axis. Callback results may be tensors, Lua numbers, booleans, or
  Lua tables, following `apply_along_axis`; an empty axis table returns the
  input unchanged.

### Changed

- `numlua.argsort` validates its optional `descending` argument: it must be a
  boolean or `nil`, so a truthy number or string no longer silently selects
  ascending order.
- `numlua.loadtxt` and `numlua.savetxt` reject unknown option keys instead of
  ignoring them, matching `save`/`savez`.
- `numlua.loadtxt` accepts CR-only line endings in addition to LF and CRLF,
  matching Python's `splitlines`. Numeric fields never contain a carriage
  return, so normalizing before splitting cannot change values.

### Tests

- 225 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_apply_over_axes.lua` covers nested keepdims reductions on 1-D/2-D/3-D
  input, every axis and order including negative and repeated axes, same-rank
  `cumsum` and keepdims callbacks, single-number axes, empty axes, callback
  argument forwarding, scalar/boolean/Lua-table results, zero-size reductions,
  non-contiguous input, dtype preservation, and the validation and rank-error
  paths;
- selection/IO edge tests cover descending `argsort` values and flag
  validation, non-contiguous `argsort`/`take`/`take_along_axis`/`compress`/
  `flatnonzero` inputs, empty broadcast selections, CR-only and mixed line
  endings, unknown text option keys, multi-character save delimiters, int8/
  uint8 bounds, exact-range int64 and float16 text round-trips, trailing empty
  fields, and stored ZIP members that use data descriptors. `generate.lua`
  writes the descriptor fixture and documents that it is not produced through
  `numlua.savez`.

## 0.17.0 — 2026-11-22

### Added

- `numlua.apply_along_axis(func, axis, t[, ...])`, matching
  `np.apply_along_axis` for Lua callbacks. `func` receives a 1-D luatorch view
  of each slice along the 1-based `axis` (negative axes accepted) and may
  return a scalar or 1-D tensor, Lua number, boolean, or Lua table. Scalar
  results remove the axis; 1-D results append their length after the remaining
  dimensions. Extra positional arguments are forwarded, slices are visited in
  C order, and the output dtype follows the first callback result. The result
  owns independent storage. An empty selected axis is allowed; a zero-size
  non-axis dimension is rejected because no first slice exists to infer the
  result shape and dtype.

### Changed

- `numlua.argsort` rejects 0-D input with a `numlua.argsort:` error instead of
  forwarding luatorch's generic dimension message.

### Tests

- 213 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  `test_apply_along_axis.lua` covers scalar and 1-D callbacks on 1-D/2-D/3-D
  input, every axis including negative axes, C-order slice visitation, extra
  arguments, dtype propagation for tensors, numbers, booleans, and Lua tables,
  output ownership, empty axes, non-contiguous inputs, and the validation and
  error paths;
- selection/IO edge tests add `compress`/`flatnonzero` coverage, 0-D `argsort`,
  zero-size gather dimensions, non-tensor `take` indices, every numeric
  `loadtxt` dtype id, literal delimiter characters, comment-marker validation,
  `savetxt` special floats and one-row/one-column shapes, invalid format
  strings, and short or empty NPY prefixes.

## 0.16.0 — 2026-11-22

### Added

- `numlua.pad` gains the NumPy modes `"linear_ramp"`, `"maximum"`, `"mean"`,
  `"median"`, and `"minimum"`. `"linear_ramp"` accepts `end_values` through
  the existing `value` argument; the statistic modes accept `stat_length` and
  fill each side from the first or last values along the axis. All three
  options take a number, a `{before, after}` pair, or one entry per axis.
  Axes are processed in order, so later axes see earlier padding exactly as in
  `np.pad`'s corner rule. Integer end values and statistics round half to
  even before the input dtype cast, and bool input works with every statistic
  mode. The four non-constant modes without a fill argument (`"edge"`,
  `"reflect"`, `"symmetric"`, `"wrap"`) now reject a non-nil `value` instead
  of silently ignoring it.

### Tests

- 200 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  Pad parity tests build linear ramps and axis statistics with an independent
  C-order reference walker and cover 1-D/2-D/3-D input, widths larger than the
  axis, per-axis end values, every `stat_length` form, bool and integer
  rounding, dtype/storage behavior, non-contiguous input, NumPy's corner
  order, and validation errors;
- IO/selection edge tests add disabled comment markers, files without a final
  newline, numeric `loadtxt` dtype ids, `savetxt` format functions and their
  error paths, double-quoted NPY header keys for v1.0 and v3.0, and
  negative-axis plus empty `take_along_axis`/`take` selections.

## 0.15.0 — 2026-11-22

### Added

- `numlua.pad` mode `"wrap"`: each padded axis repeats cyclically, matching
  `np.pad(..., mode="wrap")`. Widths may exceed the axis length, per-axis
  before/after widths are independent, and zero-size axes can keep a
  zero-width wrap but cannot be extended by it;
- `numlua.pad` constant values follow NumPy's `constant_values` forms in
  addition to the historical scalar: a `{before, after}` pair broadcasts over
  every axis, and a table with one entry per axis gives per-axis values (each
  a number or pair). Scalar calls and the default zero fill are unchanged, and
  fills keep the input dtype.

### Changed

- `numlua.savez` and `numlua.savez_compressed` reject keys that normalize to
  the same ZIP member name (`x` and `x.npy`, for example) and the bare key
  `.npy`, before writing payloads or creating the archive. Previously the
  duplicate names silently overwrote each other on read;
- `numlua.pad` now validates numeric and one-pair `pad_width` forms as
  non-negative integers. Negative or fractional widths no longer pass through
  silently.

### Tests

- 193 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.
  Dedicated pad parity tests build wrapped expectations with an independent
  index walk and cover widths larger than the axis, 1-D/2-D/3-D and
  non-contiguous inputs, dtype/storage behavior, every constant-value form,
  and validation errors; selection/IO edge tests add empty and 0-D `select`
  operands, numeric truth testing, non-contiguous defaults, Unicode/spaced and
  colliding `.npz` member names, EOCD archive comments, invalid `.npy`
  members, multi-character text delimiters, and zero-width text tensors.

## 0.14.0 — 2026-11-22

### Added

- `.npz` member-version writing: `numlua.savez` and
  `numlua.savez_compressed` accept `{ version = 1|2|3 }` (or the dotted
  `"1.0"`/`"2.0"`/`"3.0"` strings) and write every member with that NPY header
  version. The default remains v1.0, so existing archives stay byte-identical.
  `savez_compressed` may combine `version` with `{ fallback = "stored" }`.
  Version spellings are validated by the same helper as `numlua.save`, unknown
  options are rejected, and errors are raised before member payloads or the
  output file are written;
- `numlua.select(condlist, choicelist[, default])`, matching `np.select`.
  Conditions are tested in order and the first true condition wins; missing
  matches take `default` (0 when omitted). Conditions and choices accept
  tensors or Lua scalars with the same truth testing and 0-D scalar behavior as
  `numlua.where`, and ATen performs broadcasting and dtype promotion.
  Empty/mismatched lists, invalid entries, and non-broadcastable operands raise
  a `numlua.select:` error.

### Tests

- 178 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`,
  covering byte-level `.npz` member versions for stored, compressed, and
  stored-fallback archives, scalar/empty/non-contiguous members, default
  byte-identity, and option/version validation; `select` first-true-wins,
  broadcasting, scalar and dtype behavior, non-contiguous operands, and error
  paths.

## 0.13.0 — 2026-11-21

### Added

- `numlua.save(path, tensor[, options])` can write NPY v2.0 or v3.0 with
  `{ version = 2 }` / `{ version = 3 }` (the dotted strings `"2.0"`/`"3.0"` are
  accepted too). The default remains v1.0, so existing output stays
  byte-identical. v2.0/v3.0 use the 4-byte header-length field and the same
  64-byte header alignment; unknown options and invalid versions are rejected
  before the output file is opened, and a forced v1.0 header above 65535 bytes
  still raises;
- `numlua.take` accepts 0-D and N-D integer index tensors. The selected axis is
  replaced by the index shape, a 0-D index removes the axis (a scalar result
  when `axis` is omitted), and the flattened-input form returns exactly the
  index shape, matching `np.take`'s result-shape rule. Out-of-range values now
  raise a `numlua.take:` error naming the offending 1-based index, the axis or
  flattened input, and its size, instead of forwarding ATen's 0-based message;
- byte-level NPY writer conformance tests covering all three header versions,
  the 64-byte alignment rule, header-length widths, every supported dtype, and
  0-D/empty/non-contiguous tensors.

### Changed

- `numlua.put` rejects NaN and infinite indices with a clear
  `numlua.put: indices must be finite integers` error in every mode, before any
  write is attempted.

### Tests

- 169 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`,
  covering the new writer versions, scalar/N-D `take` shapes, explicit
  selection range errors, finite-index `put` validation, and release metadata.

## 0.12.0 — 2026-11-21

### Added

- `numlua.take_along_axis(t, indices[, axis])`, the `np.take_along_axis`
  companion to `take`. Indices are 1-based integer tensors with the same rank
  as the input; non-axis size-1 dimensions broadcast in either operand; the
  selection length along the axis comes from the indices; and `axis=nil`
  flattens both operands. Out-of-range indices, including `0` and negative
  values, raise a `numlua.take_along_axis:` error, and the result owns
  independent storage;
- `numlua.load` accepts NPY v2.0 and v3.0 headers (the 4-byte header-length
  field, plus v3.0's UTF-8 header encoding) in addition to v1.0. `numlua.save`
  keeps writing v1.0, and `.npz` members may use any of the three versions;
- documentation for `take_along_axis`, the v1.0/v2.0/v3.0 reader support, and
  the view/copy boundary of per-slice selection.

### Tests

- tests for `take_along_axis` across 0-D, 1-D, 2-D, and 3-D inputs, index
  broadcasting, negative and omitted axes, every integer index dtype, empty
  selections, non-contiguous inputs, and its error paths;
- v2.0/v3.0 `.npy` round-trips, crafted v2.0 headers, truncated and unsupported
  version errors, and `.npz` archives whose members use v2.0/v3.0 headers;
- 156 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`,
  including release-metadata checks for the documented selection APIs and NPY
  version support.

## 0.11.0 — 2026-11-21

### Added

- `numlua.put(t, indices, values[, mode])`, a `np.put`-shaped flat assignment
  helper. It writes into the flattened tensor, mutates and returns `t`, accepts
  integer tensors or Lua tables for indices and values, reuses values
  cyclically, applies duplicate indices in order (last write wins), and
  supports `"raise"` (default), `"wrap"`, and `"clip"` modes under the facade's
  1-based index convention. Values are cast to the target dtype, including
  bool targets and truncation toward zero for integer targets;
- tests for `put` on 0-D, 3-D, non-contiguous, bool, and integer targets,
  including extreme wrap/clip indices and all integer index dtypes.

### Fixed

- `.npz` deflate reads now reject a declared uncompressed size beyond
  DEFLATE's 1032:1 expansion bound before allocating the output buffer, so a
  tiny corrupt archive cannot request a multi-gigabyte allocation. A wrong size
  that is still plausible reaches zlib and reports the real size mismatch, and
  a legitimate high-ratio member still round-trips;
- zlib-unavailable errors now name `NUMLUA_DISABLE_ZLIB` when that environment
  switch, rather than a missing library, disabled compression.

### Tests

- 147 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`,
  including the new `put` selection cases, the deflate expansion guard, and a
  release-metadata check that keeps `VERSION`, the rockspec, CHANGELOG,
  packaged modules, and the documented API in sync.

## 0.10.0 — 2026-11-21

### Added

- `numlua.load` accepts native-endian (`=`) `descr` values (`=f4`, `=i8`, ...)
  as aliases for the little-endian `<` spellings on little-endian hosts,
  matching NumPy's dtype parser; unsupported `=` dtypes are still rejected with
  the original spelling in the error;
- `.npz` edge coverage for empty archives and array keys already ending in
  `.npy`.

### Fixed

- ZIP writer limits are now enforced instead of silently wrapping fields:
  archives with more than 65535 members, member names above 65535 bytes,
  per-entry compressed or uncompressed sizes above 4294967295 bytes, or a
  central-directory offset above 4294967295 bytes raise an explicit
  `numlua.savez:`/`numlua.savez_compressed:` error before the output file is
  opened. ZIP64 writing remains unsupported.

### Tests

- 135 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`,
  including the new limit-boundary, no-partial-file, native-endian, empty
  archive, and pre-suffixed-key cases.

## 0.9.0 — 2026-11-21

### Added

- `numlua.savez_compressed(path, arrays[, options])`, writing deflate-compressed
  `.npz` members (ZIP method 8, raw DEFLATE) through the existing optional
  system zlib FFI, with `{ fallback = "stored" }` for zlib-less environments and
  a clear error otherwise;
- tests for compressed round-trip, method-8 headers, archive-size reduction,
  zlib-disabled error/fallback behavior, and option validation;
- broadcast/take edge-shape coverage: 0-D inputs, zero-size axes, high-rank
  right alignment, singleton axes, empty index tensors, and 0-D/empty `take`.

### Fixed

- `broadcast_arrays` now broadcasts a size-1 axis against a zero-size axis to a
  zero-size result, matching NumPy, instead of failing inside ATen `expand`;
- `take` rejects non-integer index tensors with a `numlua.take:` error instead
  of silently casting them, and reports selection with non-empty indices from
  an empty tensor or empty axis clearly.

### Tests

- 128 tests, passing with system zlib and with `NUMLUA_DISABLE_ZLIB=1`.

## 0.8.0 — 2026-11-21

### Added

- `numlua.searchsorted(sorted, values[, side])` with left/right semantics;
- `numlua.bincount(input[, weights[, minlength]])` facade;
- tests for search positions and weighted counts.

## 0.7.0 — 2026-11-21

### Added

- vector `q` tables for `numlua.quantile` and `numlua.percentile`;
- tests for flat and axis-aligned vector quantiles;
- 119 tests.

## 0.6.0 — 2026-11-21

### Added

- `numlua.flatnonzero(t)` returning 1-based flat indices;
- take coverage for flattened and axis-aligned selection;
- 118 tests.

## 0.5.0 — 2026-11-21

### Added

- `numlua.percentile` as a percent-scaled quantile alias;
- `numlua.compress(condition, tensor)` boolean-mask selection;
- tests for percentile and compress.

## 0.4.0 — 2026-11-21

### Added

- `numlua.median(t[, axis[, keepdims]])`;
- `numlua.quantile(t, q[, axis[, keepdims]])` with linear interpolation;
- tests for flat/axis medians and quantiles.

### Fixed

- `numlua.repeat` with a repeats table and no axis now flattens the input first,
  matching NumPy.

## 0.3.0 — 2026-11-21

### Added

- NumPy-style elementwise ufuncs: `add`, `subtract`, `multiply`, `divide`,
  `negative`, `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `maximum`,
  `minimum`, `power`, and `square`, with scalar/tensor operands and ATen
  broadcasting;
- `argmin(t[, axis[, keepdims]])`, the minimum counterpart of `argmax`, with
  the same 1-based flat/axis indices and `keepdims` handling;
- generated `.npy`/`.npz` fixture corpus covering 3-D/2-D shapes, all supported
  dtypes (including `float16`, `int8`, `int16`, `int32`, and `uint8`), empty
  and 0-D arrays, stored and deflate ZIP members, and big-endian rejection;
  non-contiguous write behavior is covered separately by the `.npy`/`.npz`
  round-trip tests, since a NumPy file payload is C-order by construction;
- optional deflate-compressed `.npz` reading through a system zlib loaded via
  LuaJIT FFI; stored ZIP reading/writing remains dependency-free and deflate
  fails with a clear error when zlib is unavailable;
- ZIP integrity validation for corrupt central directories, local/central CRC
  mismatches, truncated archives, encrypted/multi-disk/ZIP64 archives, and
  unsupported compression methods;
- `linalg.matrix_norm` accepts `ord=-2` (the smallest singular value), rounding
  out NumPy's supported matrix-norm orders alongside `2` and `"nuc"`;
- `bench/bench.lua` and `scripts/bench.sh` for construction, reduction,
  broadcasting, layout, and `.npy` I/O comparisons against direct ATen/raw
  Lua baselines;
- `docs/performance.md` with the dated run, machine/compiler conditions,
  method, explicit losses, and caveats;
- `swapaxes`, `moveaxis`, `atleast_1d`, `atleast_2d`, `atleast_3d`, and
  `resize` with C-order zero-fill/truncation semantics;
- `pad` modes `edge`, `reflect`, and `symmetric` in addition to `constant`;
- explicit view/copy documentation plus tests for axis permutations,
  zero-size dimensions, negative axes, invalid modes, and independent storage;
- a large layout regression test proving documented views do not silently copy
  and that non-contiguous `ravel` does copy.

### Tests

- 112 tests, passing with system zlib available and with
  `NUMLUA_DISABLE_ZLIB=1`; the `.npz` suite now covers encrypted, multi-disk,
  ZIP64, and inconsistent local-header rejection.

## 0.2.0 — 2026-11-19

### Added

- `broadcast_to`, `broadcast_arrays`, `tile`, `repeat_`, `flip`, `roll`, `pad`,
  `diff`, `cumsum`, `cumprod`, `argsort`, and `take`;
- `linalg.pinv`, `linalg.lstsq`, and `linalg.matrix_norm`;
- `promote_types`, `result_type`, and `can_cast` safe-promotion helpers;
- stored-ZIP `.npz` support via `savez`/`loadz`;
- committed `.npy` fixtures for NumPy interoperability;
- LuaRocks package `numlua-0.2.0-1` and CI against luatorch.

### Tests

- 88 tests.

## 0.1.0

- initial NumPy-shaped facade over luatorch;
- constructors, shape/reduction/predicate helpers, `.npy` and text I/O.
