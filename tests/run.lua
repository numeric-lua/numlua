--
-- numlua test runner.
--
--   LUA_PATH="../../lua/?.lua;../../lua/?/init.lua;./?.lua;./?/init.lua;;" \
--     luajit tests/run.lua
--
-- Test files are plain scripts that call test("name", function() ... end).
-- No luarocks or other external test dependency is used.
--

local script = arg and arg[0] or "tests/run.lua"
local root = script:match("^(.*)[/\\]tests[/\\][^/\\]+$")
if root == nil or root == "" then
  root = "."
end
root = root:gsub("/+$", "")
if root == "" then
  root = "."
end
package.path = table.concat({
  root .. "/?.lua",
  root .. "/?/init.lua",
  root .. "/../luatorch/lua/?.lua",
  root .. "/../luatorch/lua/?/init.lua",
  root .. "/../../luatorch/lua/?.lua",
  root .. "/../../luatorch/lua/?/init.lua",
  root .. "/../../lua/?.lua",
  root .. "/../../lua/?/init.lua",
  package.path,
}, ";")

TMPDIR = root .. "/tests/.tmp"

local passed, failed = 0, 0
local failures = {}
local current_file = "?"

function test(name, fn)
  local ok, err = pcall(fn)
  if ok then
    passed = passed + 1
    io.write(".")
  else
    failed = failed + 1
    failures[#failures + 1] = string.format("[%s] %s\n  %s",
      current_file, name, tostring(err):gsub("\n", "\n  "))
    io.write("F")
  end
  io.flush()
end

local function describe(value)
  if type(value) == "string" then
    return string.format("%q", value)
  end
  if type(value) == "table" then
    local parts = {}
    for i = 1, #value do
      parts[i] = describe(value[i])
    end
    return "{" .. table.concat(parts, ", ") .. "}"
  end
  return tostring(value)
end

local function compare(actual, expected, tolerance, path)
  if type(expected) == "table" then
    if type(actual) ~= "table" then
      error(string.format("%s: expected a table, got %s",
        path, type(actual)), 0)
    end
    local expected_count = 0
    for key, value in pairs(expected) do
      expected_count = expected_count + 1
      compare(actual[key], value, tolerance,
        path .. "[" .. tostring(key) .. "]")
    end
    local actual_count = 0
    for _ in pairs(actual) do
      actual_count = actual_count + 1
    end
    if actual_count ~= expected_count then
      error(string.format("%s: expected %d values, got %d",
        path, expected_count, actual_count), 0)
    end
    return
  end
  if type(expected) == "number" and type(actual) == "number" then
    if math.abs(actual - expected) > tolerance then
      error(string.format("%s: expected %.12g, got %.12g (tolerance %.3g)",
        path, expected, actual, tolerance), 0)
    end
    return
  end
  if actual ~= expected then
    error(string.format("%s: expected %s, got %s",
      path, describe(expected), describe(actual)), 0)
  end
end

function assert_eq(actual, expected, message)
  local ok, err = pcall(compare, actual, expected, 0, "value")
  if not ok then
    error((message or "assert_eq failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_near(actual, expected, tolerance, message)
  tolerance = tolerance or 1e-5
  local ok, err = pcall(compare, actual, expected, tolerance, "value")
  if not ok then
    error((message or "assert_near failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_true(value, message)
  if not value then
    error(message or "expected a truthy value", 2)
  end
end

function assert_false(value, message)
  if value then
    error(message or "expected a falsy value", 2)
  end
end

function assert_error(fn, substring)
  local ok, err = pcall(fn)
  if ok then
    error("expected an error" ..
      (substring and (" containing '" .. substring .. "'") or ""), 2)
  end
  local message = tostring(err)
  if substring and not message:find(substring, 1, true) then
    error(string.format("error %q does not contain %q", message, substring), 2)
  end
end

function assert_tensor(actual, expected, tolerance, message)
  assert_true(require("torch").is_tensor(actual),
    message or "expected a luatorch Tensor")
  local ok, err = pcall(compare, actual:totable(), expected,
    tolerance or 1e-5, "tensor")
  if not ok then
    error((message or "assert_tensor failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_shape(tensor, expected, message)
  assert_eq(tensor:sizes(), expected, message or "unexpected tensor shape")
end

function assert_dtype(tensor, expected, message)
  assert_eq(tensor:dtype(), expected, message or "unexpected tensor dtype")
end

local files = {
  "test_constructors.lua",
  "test_mgrid.lua",
  "test_binary_repr.lua",
  "test_base_repr.lua",
  "test_array2string.lua",
  "test_printoptions.lua",
  "test_printoptions2.lua",
  "test_formatting_float.lua",
  "test_formatting_special.lua",
  "test_unique_api.lua",
  "test_array_api2.lua",
  "test_histogram_bins.lua",
  "test_random10.lua",
  "test_space_eye.lua",
  "test_bitwise_aliases.lua",
  "test_format_float_options.lua",
  "test_histogram_nd_bins.lua",
  "test_formatting_twod.lua",
  "test_formatting_nd.lua",
  "test_window_nd.lua",
  "test_iterators.lua",
  "test_linalg_options.lua",
  "test_matrix_norm_axis.lua",
  "test_norm_matrix_axis.lua",
  "test_npy_options.lua",
  "test_npz_options.lua",
  "test_text_options.lua",
  "test_genfromtxt_header.lua",
  "test_unique_equal_nan.lua",
  "test_interp_period.lua",
  "test_sort_stable.lua",
  "test_text_helpers.lua",
  "test_lexsort_nd.lua",
  "test_partition_negative.lua",
  "test_indices_sparse.lua",
  "test_fill_diagonal_nd.lua",
  "test_set_assume_unique.lua",
  "test_set_return_indices.lua",
  "test_pad_empty.lua",
  "test_take_mode.lua",
  "test_choose_mode.lua",
  "test_insert_multiple.lua",
  "test_roll_multi.lua",
  "test_flip_all.lua",
  "test_pad_reflect_type.lua",
  "test_pad_mode_table.lua",
  "test_pad_callable.lua",
  "test_delete_mask.lua",
  "test_take_table_indices.lua",
  "test_along_axis_tables.lua",
  "test_setxor_indices.lua",
  "test_delete_slice.lua",
  "test_insert_slice.lua",
  "test_insert_slice_append.lua",
  "test_rollaxis_negative.lua",
  "test_ravel_mode.lua",
  "test_isclose_tolerances.lua",
  "test_frombuffer.lua",
  "test_frombuffer_int.lua",
  "test_frombuffer_dtype_aliases.lua",
  "test_frombuffer_big_endian.lua",
  "test_frombuffer_float.lua",
  "test_tobytes.lua",
  "test_tobytes_order.lua",
  "test_broadcast_arraylike.lua",
  "test_broadcast_to_arraylike.lua",
  "test_atleast_arraylike.lua",
  "test_shape_arraylike.lua",
  "test_moveaxis_arraylike.lua",
  "test_flip_roll_arraylike.lua",
  "test_tile_repeat_arraylike.lua",
  "test_diag_tri_arraylike.lua",
  "test_sort_diff_arraylike.lua",
  "test_stats_arraylike.lua",
  "test_reductions_arraylike.lua",
  "test_reductions_more_arraylike.lua",
  "test_nan_reductions_arraylike.lua",
  "test_nan_more_arraylike.lua",
  "test_quantile_cov_arraylike.lua",
  "test_median_logical_arraylike.lua",
  "test_search_nonzero_arraylike.lua",
  "test_hist_partition_arraylike.lua",
  "test_unique_arraylike.lua",
  "test_unary_arraylike.lua",
  "test_binary_arraylike.lua",
  "test_comparison_arraylike.lua",
  "test_logical_arraylike.lua",
  "test_clip_select_arraylike.lua",
  "test_join_arraylike.lua",
  "test_mutate_arraylike.lua",
  "test_split_arraylike.lua",
  "test_apply_misc_arraylike.lua",
  "test_indices_string_arraylike.lua",
  "test_copy_shape_arraylike.lua",
  "test_enum_bits_arraylike.lua",
  "test_view_enum_arraylike.lua",
  "test_inplace_along_arraylike.lua",
  "test_dtype_bytes_arraylike.lua",
  "test_angle_log_arraylike.lua",
  "test_linalg_arraylike.lua",
  "test_linalg_core_arraylike.lua",
  "test_block_piecewise_arraylike.lua",
  "test_copyto_linalg_arraylike.lua",
  "test_linalg_rest_arraylike.lua",
  "test_linalg_more_arraylike.lua",
  "test_linalg_factor_arraylike.lua",
  "test_io_arraylike.lua",
  "test_fromstring.lua",
  "test_like_copyto_arraylike.lua",
  "test_adjacent_arraylike.lua",
  "test_product_more_arraylike.lua",
  "test_real_fmod_arraylike.lua",
  "test_round_real_arraylike.lua",
  "test_numpy_aliases.lua",
  "test_shape_introspection.lua",
  "test_misc_parity.lua",
  "test_ndindex_aliases.lua",
  "test_numpy2_aliases.lua",
  "test_more_aliases.lua",
  "test_more_numpy_aliases.lua",
  "test_kron_r_c.lua",
  "test_counts_fmax.lua",
  "test_floor_roots.lua",
  "test_financial.lua",
  "test_financial_more.lua",
  "test_windows.lua",
  "test_windows_more.lua",
  "test_windows_extra.lua",
  "test_windows_general.lua",
  "test_require_aliases.lua",
  "test_expand_cheb_kind.lua",
  "test_unique_unsorted.lua",
  "test_comparison_ufuncs.lua",
  "test_bitwise_tables.lua",
  "test_gcd_full.lua",
  "test_dtype_tables_round.lua",
  "test_quantile_methods_more.lua",
  "test_quantile_fft_helpers.lua",
  "test_squeeze_axes.lua",
  "test_genfromtxt_options.lua",
  "test_stride_tricks.lua",
  "test_chebyshev.lua",
  "test_chebyshev_more.lua",
  "test_chebyshev_nd_fit.lua",
  "test_chebyshev_extra.lua",
  "test_chebyshev_basis.lua",
  "test_chebyshev_convert.lua",
  "test_chebyshev_vander_nd.lua",
  "test_chebyshev_nd_power_fit.lua",
  "test_legendre.lua",
  "test_legendre_more.lua",
  "test_legendre_more2.lua",
  "test_legendre_nd_companion.lua",
  "test_legendre_nd_more.lua",
  "test_legendre_arithmetic.lua",
  "test_hermite.lua",
  "test_hermite_more.lua",
  "test_hermite_arithmetic.lua",
  "test_hermite_nd_companion.lua",
  "test_hermite_nd_more.lua",
  "test_hermite_nd_power_fit.lua",
  "test_laguerre.lua",
  "test_laguerre_more.lua",
  "test_laguerre_arithmetic.lua",
  "test_laguerre_nd_companion.lua",
  "test_laguerre_nd_more.lua",
  "test_laguerre_nd_power_fit.lua",
  "test_hermite_e.lua",
  "test_hermite_e_more.lua",
  "test_hermite_e_arithmetic.lua",
  "test_hermite_e_nd_companion.lua",
  "test_hermite_e_nd_more.lua",
  "test_hermite_e_nd_power_fit.lua",
  "test_polynomial_module.lua",
  "test_polynomial_module_more.lua",
  "test_polynomial_module_roots.lua",
  "test_polynomial_module_nd_fit.lua",
  "test_polynomial_module_nd_more.lua",
  "test_polyval_nd_roots_slices.lua",
  "test_minmax_iterable_aliases.lua",
  "test_topk_dtype_aliases.lua",
  "test_error_compat.lua",
  "test_fortran_busday.lua",
  "test_busdaycalendar_compat_more.lua",
  "test_array_utils_memory.lua",
  "test_format_io.lua",
  "test_format_io_write.lua",
  "test_random_state_format_more.lua",
  "test_numpyversion_utils.lua",
  "test_io_compat_options.lua",
  "test_poly1d.lua",
  "test_fit_full.lua",
  "test_polyfit_legacy_more.lua",
  "test_poly1d_more.lua",
  "test_testing_helpers.lua",
  "test_testing_helpers_more.lua",
  "test_arrayterator_flatiter.lua",
  "test_npzfile_version.lua",
  "test_random_generator.lua",
  "test_random_generator_more.lua",
  "test_datasource.lua",
  "test_trim_zeros_nd.lua",
  "test_reduction_axis_tables.lua",
  "test_reduction_axis_tables_more.lua",
  "test_reduction_axis_tables_extra.lua",
  "test_reduction_axis_tables_boolean.lua",
  "test_quantile_average_axis_tables.lua",
  "test_average_meshgrid_misc.lua",
  "test_shuffle_axis_showconfig.lua",
  "test_poly1d_arraylike.lua",
  "test_poly1d_io_ufunc.lua",
  "test_io_like_memmap.lua",
  "test_combine_promotion.lua",
  "test_product_promotion.lua",
  "test_product_more_promotion.lua",
  "test_linear_promotion.lua",
  "test_linalg_int_promotion.lua",
  "test_gzip_text_memmap.lua",
  "test_flatiter_print_ulp.lua",
  "test_fft_api.lua",
  "test_eig_complex.lua",
  "test_complex_helpers.lua",
  "test_complex_more.lua",
  "test_complex_ops_more.lua",
  "test_lib_compat_scimath.lua",
  "test_complex_numeric_more.lua",
  "test_polyutils_constants.lua",
  "test_vecdot_polyutils_sqrtm.lua",
  "test_complex_stats_quantile_polyval.lua",
  "test_complex_nan_unique.lua",
  "test_complex_misc_more.lua",
  "test_complex_poly_bin_lex.lua",
  "test_polynomial_complex_eval.lua",
  "test_complex_poly_roots_arith.lua",
  "test_polynomial_basis_complex_arith.lua",
  "test_polynomial_basis_complex_calc.lua",
  "test_polynomial_basis_complex_muldiv.lua",
  "test_polynomial_basis_complex_roots.lua",
  "test_polynomial_companion_complex.lua",
  "test_complex_extrema.lua",
  "test_polynomial_complex_line_interp.lua",
  "test_complex_clip_hist_linspace.lua",
  "test_complex_constructors_space.lua",
  "test_complex_linalg_more.lua",
  "test_polynomial_classes.lua",
  "test_polynomial_class_more.lua",
  "test_polynomial_class_mapping.lua",
  "test_polynomial_class_parity.lua",
  "test_compat_modules.lua",
  "test_parity_misc_round2.lua",
  "test_complex_trig_hyperbolic.lua",
  "test_complex_exp_log_angle.lua",
  "test_txt_complex.lua",
  "test_complex_rejections.lua",
  "test_complex_eigh_rejections.lua",
  "test_einsum_repeated_ellipsis.lua",
  "test_complex_rejections2.lua",
  "test_block_nd_compat_round3.lua",
  "test_compat_round4.lua",
  "test_warnings_testing_round5.lua",
  "test_unwrap_round6.lua",
  "test_buffer_random_round7.lua",
  "test_tobytes_random_round8.lua",
  "test_eig_rawio_round9.lua",
  "test_kron_format_parser_round10.lua",
  "test_einsum_poly_info_round11.lua",
  "test_poly1d_testing_round12.lua",
  "test_atleast_nd_constants.lua",
  "test_array_repr.lua",
  "test_issubdtype.lua",
  "test_dtype_utils.lua",
  "test_dtype_meta.lua",
  "test_dtype_info_adjacent.lua",
  "test_polyfit_cov_weights.lua",
  "test_array_predicates.lua",
  "test_vectorize.lua",
  "test_vectorize_extra.lua",
  "test_random.lua",
  "test_random2.lua",
  "test_random3.lua",
  "test_random4.lua",
  "test_random5.lua",
  "test_random6.lua",
  "test_random7.lua",
  "test_random8.lua",
  "test_creation_options.lua",
  "test_random9.lua",
  "test_cast_options.lua",
  "test_ndindex.lua",
  "test_ndenumerate.lua",
  "test_block.lua",
  "test_copyto_putmask.lua",
  "test_place_fill.lua",
  "test_copy_contiguous.lua",
  "test_tensordot.lua",
  "test_einsum.lua",
  "test_fromiter.lua",
  "test_fromstring.lua",
  "test_fromregex.lua",
  "test_fromregex_multi.lua",
  "test_genfromtxt_invalid.lua",
  "test_genfromtxt_names.lua",
  "test_packbits.lua",
  "test_bitwise.lua",
  "test_packbits_axis.lua",
  "test_logspace.lua",
  "test_meshgrid.lua",
  "test_like.lua",
  "test_shape.lua",
  "test_rollaxis.lua",
  "test_stacking.lua",
  "test_split.lua",
  "test_diag.lua",
  "test_vander_tri.lua",
  "test_diagonal.lua",
  "test_reductions.lua",
  "test_product_ptp.lua",
  "test_trapezoid.lua",
  "test_interp.lua",
  "test_polynomial.lua",
  "test_poly_arith.lua",
  "test_poly_roots.lua",
  "test_poly_calc.lua",
  "test_statistics.lua",
  "test_average.lua",
  "test_cov.lua",
  "test_histogram.lua",
  "test_histogram2d.lua",
  "test_histogramdd.lua",
  "test_nan_reductions.lua",
  "test_nan_utils.lua",
  "test_nanmedian.lua",
  "test_nanquantile.lua",
  "test_nanquantile_methods.lua",
  "test_nan_arg.lua",
  "test_predicates.lua",
  "test_close.lua",
  "test_select.lua",
  "test_piecewise.lua",
  "test_ufuncs.lua",
  "test_ufunc_extras.lua",
  "test_ufunc_more.lua",
  "test_extra_ufuncs.lua",
  "test_trig_extra.lua",
  "test_extra_math2.lua",
  "test_misc_ufuncs.lua",
  "test_convolve_i0.lua",
  "test_angle_sinc.lua",
  "test_heaviside_iqr.lua",
  "test_manipulation.lua",
  "test_diff_edges.lua",
  "test_gradient.lua",
  "test_gradient_edge2.lua",
  "test_unwrap.lua",
  "test_pad.lua",
  "test_apply_along_axis.lua",
  "test_apply_over_axes.lua",
  "test_selection.lua",
  "test_put_along_axis.lua",
  "test_delete.lua",
  "test_insert.lua",
  "test_negative_indices.lua",
  "test_compress_axis.lua",
  "test_numpy_helpers.lua",
  "test_unique_axis.lua",
  "test_set_ops.lua",
  "test_isin.lua",
  "test_quantile_methods.lua",
  "test_choose.lua",
  "test_trim_extract.lua",
  "test_partition.lua",
  "test_indices.lua",
  "test_indices_from.lua",
  "test_mask_indices.lua",
  "test_digitize.lua",
  "test_searchsorted_sorter.lua",
  "test_index_conversion.lua",
  "test_layout_extensions.lua",
  "test_broadcast_shapes.lua",
  "test_rotate.lua",
  "test_npz.lua",
  "test_load_npz.lua",
  "test_npz_handles.lua",
  "test_zip64.lua",
  "test_dtype_promotion.lua",
  "test_linalg.lua",
  "test_linalg_extra.lua",
  "test_linalg_more.lua",
  "test_linalg_lu.lua",
  "test_linalg_lu_solve.lua",
  "test_linalg_aliases.lua",
  "test_multi_dot_batch.lua",
  "test_batched_linalg.lua",
  "test_batched_linalg2.lua",
  "test_batched_linalg3.lua",
  "test_tensorinv.lua",
  "test_tensorsolve.lua",
  "test_linalg_facade.lua",
  "test_dot.lua",
  "test_inner_outer.lua",
  "test_cross.lua",
  "test_dtype.lua",
  "test_npy.lua",
  "test_npy_handles.lua",
  "test_raw_io.lua",
  "test_raw_text.lua",
  "test_npy_versions.lua",
  "test_npy_fixtures.lua",
  "test_generated_fixtures.lua",
  "test_txt.lua",
  "test_txt_handles.lua",
  "test_quotechar.lua",
  "test_bool_text.lua",
  "test_genfromtxt.lua",
  "test_errors.lua",
  "test_release.lua",
}

for _, file in ipairs(files) do
  local chunk, load_error = loadfile(root .. "/tests/" .. file)
  if chunk == nil then
    io.write("\n")
    io.stderr:write("cannot load " .. file .. ": " .. tostring(load_error) .. "\n")
    os.exit(2)
  end
  current_file = file
  chunk()
end

io.write("\n")
if failed > 0 then
  io.stderr:write("\n" .. table.concat(failures, "\n\n") .. "\n")
  io.stderr:write(string.format("\n%d passed, %d failed\n", passed, failed))
  os.exit(1)
end
print(string.format("%d tests passed", passed))
