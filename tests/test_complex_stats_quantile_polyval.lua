--
-- Complex quantile/percentile/nanmedian/polyval support.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("quantile supports complex scalar and axis queries", function()
  local values = complex_from({ 4, 1, 3, 2 }, { 1, 4, 2, 3 })
  local median = numlua.quantile(values, 0.5)
  assert_true(median:is_complex())
  assert_eq(median:dtype(), "complex128")
  assert_shape(median, {})
  assert_near(median:real():item(), 2.5, 1e-9)
  assert_near(median:imag():item(), 2.5, 1e-9)
  local matrix = complex_from({ { 1, 4 }, { 2, 3 } },
    { { 4, 1 }, { 3, 2 } })
  local row_median = numlua.quantile(matrix, 0.5, 2)
  assert_true(row_median:is_complex())
  assert_shape(row_median, { 2 })
  assert_near(row_median:real():totable(), { 2.5, 2.5 }, 1e-9)
  assert_near(row_median:imag():totable(), { 2.5, 2.5 }, 1e-9)
  local keep = numlua.quantile(matrix, 0.5, 2, true)
  assert_shape(keep, { 2, 1 })
  assert_error(function() numlua.quantile(values, 2) end, "q")
end)

test("quantile q tables and axis tables support complex values", function()
  local values = complex_from({ 1, 2, 3, 4 }, { 0, 1, 2, 3 })
  local qs = numlua.quantile(values, { 0, 0.5, 1 })
  assert_true(qs:is_complex())
  assert_shape(qs, { 3 })
  assert_near(qs:real():totable(), { 1, 2.5, 4 }, 1e-9)
  assert_near(qs:imag():totable(), { 0, 1.5, 3 }, 1e-9)
  local matrix = complex_from({ { 1, 2 }, { 3, 4 } },
    { { 0, 1 }, { 2, 3 } })
  local table_axis = numlua.quantile(matrix, 0.5, { 1, 2 })
  assert_true(table_axis:is_complex())
  assert_shape(table_axis, {})
  assert_near(table_axis:real():item(), 2.5, 1e-9)
  assert_near(table_axis:imag():item(), 1.5, 1e-9)
  local method = numlua.quantile(values, 0.5, nil, false, "lower")
  assert_near(method:real():item(), 2, 1e-9)
  assert_near(method:imag():item(), 1, 1e-9)
end)

test("percentile supports complex inputs", function()
  local values = complex_from({ 1, 2, 3, 4 }, { 0, 1, 2, 3 })
  local p50 = numlua.percentile(values, 50)
  assert_true(p50:is_complex())
  assert_near(p50:real():item(), 2.5, 1e-9)
  assert_near(p50:imag():item(), 1.5, 1e-9)
  local table_values = numlua.percentile(values, { 25, 50 })
  assert_true(table_values:is_complex())
  assert_shape(table_values, { 2 })
  assert_near(table_values:real():totable(), { 1.75, 2.5 }, 1e-9)
  assert_near(table_values:imag():totable(), { 0.75, 1.5 }, 1e-9)
  local axis = numlua.percentile(
    complex_from({ { 1, 3 }, { 2, 4 } }, { { 0, 2 }, { 1, 3 } }),
    50, 2)
  assert_true(axis:is_complex())
  assert_shape(axis, { 2 })
  assert_error(function() numlua.percentile(values, 120) end, "percentile")
end)

test("nanmedian ignores complex entries with NaN components", function()
  local real = torch.tensor({ 1, 0 / 0, 3, 5 }, { dtype = "float64" })
  local imag = torch.tensor({ 2, 4, 0 / 0, 6 }, { dtype = "float64" })
  local z = torch.complex(real, imag)
  local median = numlua.nanmedian(z)
  assert_true(median:is_complex())
  assert_shape(median, {})
  assert_near(median:real():item(), 3, 1e-9)
  assert_near(median:imag():item(), 4, 1e-9)
  local all_nan = torch.complex(
    torch.tensor({ 0 / 0, 0 / 0 }, { dtype = "float64" }),
    torch.tensor({ 1, 2 }, { dtype = "float64" }))
  local missing = numlua.nanmedian(all_nan)
  assert_true(missing:real():item() ~= missing:real():item())
  local matrix = torch.complex(
    torch.tensor({ { 1, 0 / 0, 3 }, { 2, 4, 6 } },
      { dtype = "float64" }),
    torch.tensor({ { 0, 1, 2 }, { 1, 2, 3 } }, { dtype = "float64" }))
  local rows = numlua.nanmedian(matrix, 2)
  assert_true(rows:is_complex())
  assert_shape(rows, { 2 })
  assert_near(rows:real():totable(), { 2, 4 }, 1e-9)
  assert_near(rows:imag():totable(), { 1, 2 }, 1e-9)
  local keep = numlua.nanmedian(matrix, 2, true)
  assert_shape(keep, { 2, 1 })
end)

test("polyval supports complex coefficients and points", function()
  local coefficients = complex_from({ 3, 2, 1 }, { 0, 1, 0 })
  local at_two = numlua.polyval(coefficients, 2)
  assert_true(at_two:is_complex())
  assert_near(at_two:real():item(), 17, 1e-9)
  assert_near(at_two:imag():item(), 2, 1e-9)
  local point = complex_from({ 2 }, { 1 })
  local complex_point = numlua.polyval(coefficients, point)
  assert_true(complex_point:is_complex())
  assert_shape(complex_point, { 1 })
  -- 3*(2+j)^2 + (2+j)*(2+j) + 1 = 9+12j + 3+4j + 1 = 13+16j
  assert_near(complex_point:real():get(1), 13, 1e-9)
  assert_near(complex_point:imag():get(1), 16, 1e-9)
  local table_points = numlua.polyval(
    numlua.array({ 2, 1 }, { dtype = "float64" }), point)
  assert_true(table_points:is_complex())
  assert_near(table_points:real():get(1), 5, 1e-9)
  assert_near(table_points:imag():get(1), 2, 1e-9)
  local real = numlua.polyval({ 1, 2, 3 }, { 0, 1, 2 })
  assert_true(not real:is_complex())
  assert_near(real:totable(), { 3, 6, 11 }, 1e-9)
end)
