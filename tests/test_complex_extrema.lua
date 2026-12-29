--
-- Complex lexicographic extrema, arg-extrema, ptp, and nan variants.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("max/min use lexicographic complex ordering", function()
  local values = complex_from({ 1, 3, 3, 2 }, { 4, 1, 5, 2 })
  local maximum = numlua.max(values)
  assert_true(maximum:is_complex())
  assert_shape(maximum, {})
  assert_near(maximum:real():item(), 3, 1e-9)
  assert_near(maximum:imag():item(), 5, 1e-9)
  local minimum = numlua.min(values)
  assert_true(minimum:is_complex())
  assert_near(minimum:real():item(), 1, 1e-9)
  assert_near(minimum:imag():item(), 4, 1e-9)
  local matrix = complex_from({ { 1, 2, 3 }, { 3, 0, 2 } },
    { { 4, 2, 1 }, { 5, 9, 1 } })
  local row_max = numlua.max(matrix, 2)
  assert_true(row_max:is_complex())
  assert_shape(row_max, { 2 })
  assert_near(row_max:real():totable(), { 3, 3 }, 1e-9)
  assert_near(row_max:imag():totable(), { 1, 5 }, 1e-9)
  local row_min = numlua.min(matrix, 2)
  assert_near(row_min:real():totable(), { 1, 0 }, 1e-9)
  assert_near(row_min:imag():totable(), { 4, 9 }, 1e-9)
  assert_shape(numlua.max(matrix, 2, true), { 2, 1 })
  assert_shape(numlua.max(matrix, nil, true), { 1, 1 })
  local table_max = numlua.max(matrix, { 1, 2 })
  assert_shape(table_max, {})
  assert_near(table_max:real():item(), 3, 1e-9)
  assert_near(table_max:imag():item(), 5, 1e-9)
  assert_error(function() numlua.max(values, 3) end, "axis")
end)

test("argmax/argmin use lexicographic complex ordering", function()
  local values = complex_from({ 1, 3, 3, 2 }, { 4, 1, 5, 2 })
  local index_max = numlua.argmax(values)
  local index_min = numlua.argmin(values)
  assert_eq(index_max:dtype(), "int64")
  assert_eq(index_min:dtype(), "int64")
  assert_shape(index_max, {})
  assert_near(index_max:item(), 3, 1e-9)
  assert_near(index_min:item(), 1, 1e-9)
  local matrix = complex_from({ { 1, 2, 3 }, { 3, 0, 2 } },
    { { 4, 2, 1 }, { 5, 9, 1 } })
  local row_argmax = numlua.argmax(matrix, 2)
  assert_shape(row_argmax, { 2 })
  assert_tensor(row_argmax, { 3, 1 })
  local row_argmin = numlua.argmin(matrix, 2)
  assert_tensor(row_argmin, { 1, 2 })
  assert_shape(numlua.argmax(matrix, 2, true), { 2, 1 })
  local flat_max = numlua.argmax(matrix)
  local flat_min = numlua.argmin(matrix)
  assert_near(flat_max:item(), 4, 1e-9)
  assert_near(flat_min:item(), 5, 1e-9)
  assert_error(function() numlua.argmax(values, 3) end, "axis")
end)

test("ptp/minmax support complex lexicographic extremes", function()
  local values = complex_from({ 1, 3, 3, 2 }, { 4, 1, 5, 2 })
  local minimum, maximum = numlua.minmax(values)
  assert_true(minimum:is_complex())
  assert_true(maximum:is_complex())
  assert_near(minimum:real():item(), 1, 1e-9)
  assert_near(maximum:real():item(), 3, 1e-9)
  local range = numlua.ptp(values)
  assert_true(range:is_complex())
  assert_shape(range, {})
  assert_near(range:real():item(), 2, 1e-9)
  assert_near(range:imag():item(), 1, 1e-9)
  local matrix = complex_from({ { 1, 2, 3 }, { 3, 0, 2 } },
    { { 4, 2, 1 }, { 5, 9, 1 } })
  local row_range = numlua.ptp(matrix, 2)
  assert_true(row_range:is_complex())
  assert_shape(row_range, { 2 })
  assert_near(row_range:real():totable(), { 2, 3 }, 1e-9)
  assert_near(row_range:imag():totable(), { -3, -4 }, 1e-9)
  local table_range = numlua.ptp(matrix, { 1, 2 })
  assert_shape(table_range, {})
  assert_near(table_range:real():item(), 3, 1e-9)
  assert_near(table_range:imag():item(), -4, 1e-9)
end)

test("nanmin/nanmax ignore complex entries with NaN components", function()
  local values = torch.complex(
    torch.tensor({ 1, 0 / 0, 3, 5 }, { dtype = "float64" }),
    torch.tensor({ 2, 4, 0 / 0, 6 }, { dtype = "float64" }))
  local maximum = numlua.nanmax(values)
  local minimum = numlua.nanmin(values)
  assert_true(maximum:is_complex())
  assert_true(minimum:is_complex())
  assert_near(maximum:real():item(), 5, 1e-9)
  assert_near(maximum:imag():item(), 6, 1e-9)
  assert_near(minimum:real():item(), 1, 1e-9)
  assert_near(minimum:imag():item(), 2, 1e-9)
  local all_nan = torch.complex(
    torch.tensor({ 0 / 0, 0 / 0 }, { dtype = "float64" }),
    torch.tensor({ 1, 2 }, { dtype = "float64" }))
  local missing = numlua.nanmax(all_nan)
  assert_true(missing:is_complex())
  assert_true(missing:real():item() ~= missing:real():item())
  assert_true(missing:imag():item() ~= missing:imag():item())
  local matrix = torch.complex(
    torch.tensor({ { 1, 0 / 0, 3 }, { 2, 4, 6 } },
      { dtype = "float64" }),
    torch.tensor({ { 0, 1, 2 }, { 1, 2, 3 } }, { dtype = "float64" }))
  local row_max = numlua.nanmax(matrix, 2)
  assert_shape(row_max, { 2 })
  assert_near(row_max:real():totable(), { 3, 6 }, 1e-9)
  assert_near(row_max:imag():totable(), { 2, 3 }, 1e-9)
  local row_min = numlua.nanmin(matrix, 2)
  assert_near(row_min:real():totable(), { 1, 2 }, 1e-9)
  assert_near(row_min:imag():totable(), { 0, 1 }, 1e-9)
  local table_max = numlua.nanmax(matrix, { 1, 2 })
  assert_shape(table_max, {})
  assert_near(table_max:real():item(), 6, 1e-9)
  assert_near(table_max:imag():item(), 3, 1e-9)
end)

test("nanargmin/nanargmax ignore complex NaN entries and reject all-NaN", function()
  local values = torch.complex(
    torch.tensor({ 1, 0 / 0, 3, 5 }, { dtype = "float64" }),
    torch.tensor({ 2, 4, 0 / 0, 6 }, { dtype = "float64" }))
  assert_near(numlua.nanargmax(values):item(), 4, 1e-9)
  assert_near(numlua.nanargmin(values):item(), 1, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 0 / 0, 3 }, { 2, 4, 6 } },
      { dtype = "float64" }),
    torch.tensor({ { 0, 1, 2 }, { 1, 2, 3 } }, { dtype = "float64" }))
  assert_tensor(numlua.nanargmax(matrix, 2), { 3, 3 })
  assert_tensor(numlua.nanargmin(matrix, 2), { 1, 1 })
  assert_shape(numlua.nanargmax(matrix, 2, true), { 2, 1 })
  local all_nan = torch.complex(
    torch.tensor({ 0 / 0, 0 / 0 }, { dtype = "float64" }),
    torch.tensor({ 1, 2 }, { dtype = "float64" }))
  assert_error(function() numlua.nanargmax(all_nan) end, "all-NaN")
  assert_error(function() numlua.nanargmin(all_nan) end, "all-NaN")
end)
