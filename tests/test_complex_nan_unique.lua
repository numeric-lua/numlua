--
-- Complex NaN-aware quantile/cumulative ops and unique/set helpers.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("nanquantile/nanpercentile ignore complex NaN entries", function()
  local z = torch.complex(
    torch.tensor({ 1, 0 / 0, 3, 5 }, { dtype = "float64" }),
    torch.tensor({ 2, 4, 6, 0 / 0 }, { dtype = "float64" }))
  local median = numlua.nanquantile(z, 0.5)
  assert_true(median:is_complex())
  assert_shape(median, {})
  assert_near(median:real():item(), 2, 1e-9)
  assert_near(median:imag():item(), 4, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 0 / 0, 3 }, { 2, 4, 6 } },
      { dtype = "float64" }),
    torch.tensor({ { 0, 1, 2 }, { 1, 2, 3 } }, { dtype = "float64" }))
  local row_q = numlua.nanquantile(matrix, 0.5, 2)
  assert_true(row_q:is_complex())
  assert_shape(row_q, { 2 })
  assert_near(row_q:real():totable(), { 2, 4 }, 1e-9)
  assert_near(row_q:imag():totable(), { 1, 2 }, 1e-9)
  local qs = numlua.nanquantile(z, { 0, 0.5, 1 })
  assert_true(qs:is_complex())
  assert_shape(qs, { 3 })
  assert_near(qs:real():totable(), { 1, 2, 3 }, 1e-9)
  assert_near(qs:imag():totable(), { 2, 4, 6 }, 1e-9)
  local percentile = numlua.nanpercentile(z, 50)
  assert_near(percentile:real():item(), 2, 1e-9)
  assert_near(percentile:imag():item(), 4, 1e-9)
  local all_nan = complex_from({ 0 / 0, 0 / 0 }, { 1, 2 })
  local missing = numlua.nanquantile(all_nan, 0.5)
  assert_true(missing:real():item() ~= missing:real():item())
end)

test("nancumsum ignores complex NaN components", function()
  local z = torch.complex(
    torch.tensor({ 1, 0 / 0, 3 }, { dtype = "float64" }),
    torch.tensor({ 2, 4, 6 }, { dtype = "float64" }))
  local result = numlua.nancumsum(z)
  assert_true(result:is_complex())
  assert_eq(result:dtype(), "complex128")
  assert_near(result:real():totable(), { 1, 1, 4 }, 1e-9)
  assert_near(result:imag():totable(), { 2, 2, 8 }, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 2 }, { 3, 0 / 0 } }, { dtype = "float64" }),
    torch.tensor({ { 0, 1 }, { 2, 3 } }, { dtype = "float64" }))
  local axis = numlua.nancumsum(matrix, 2)
  assert_true(axis:is_complex())
  assert_shape(axis, { 2, 2 })
  assert_near(axis:real():totable(), { { 1, 3 }, { 3, 3 } }, 1e-9)
  assert_near(axis:imag():totable(), { { 0, 1 }, { 2, 2 } }, 1e-9)
end)

test("nancumprod ignores complex NaN components", function()
  local z = torch.complex(
    torch.tensor({ 1, 0 / 0, 3 }, { dtype = "float64" }),
    torch.tensor({ 2, 4, 6 }, { dtype = "float64" }))
  local result = numlua.nancumprod(z)
  assert_true(result:is_complex())
  assert_eq(result:dtype(), "complex128")
  -- first 1+2j; second treated as 1; third (1+2j)*(3+6j)= -9+12j
  assert_near(result:real():totable(), { 1, 1, -9 }, 1e-9)
  assert_near(result:imag():totable(), { 2, 2, 12 }, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 2 }, { 3, 0 / 0 } }, { dtype = "float64" }),
    torch.tensor({ { 0, 1 }, { 2, 3 } }, { dtype = "float64" }))
  local axis = numlua.nancumprod(matrix, 2)
  assert_true(axis:is_complex())
  assert_shape(axis, { 2, 2 })
  assert_near(axis:real():totable(), { { 1, 2 }, { 3, 3 } }, 1e-9)
  assert_near(axis:imag():totable(), { { 0, 1 }, { 2, 2 } }, 1e-9)
end)

test("unique supports complex values and return options", function()
  local z = complex_from({ 2, 1, 2, 1 }, { 1, 3, 1, 2 })
  local values = numlua.unique(z)
  assert_true(values:is_complex())
  assert_eq(values:dtype(), "complex128")
  assert_shape(values, { 3 })
  assert_near(values:real():totable(), { 1, 1, 2 }, 1e-9)
  assert_near(values:imag():totable(), { 2, 3, 1 }, 1e-9)
  local unique_values, index, inverse, counts =
    numlua.unique(z, {
      return_index = true, return_inverse = true, return_counts = true,
    })
  assert_shape(unique_values, { 3 })
  assert_tensor(index, { 4, 2, 1 })
  assert_tensor(inverse, { 3, 2, 3, 1 })
  assert_tensor(counts, { 1, 1, 2 })
  local unsorted = numlua.unique(z, { sorted = false })
  assert_shape(unsorted, { 3 })
  assert_near(unsorted:real():totable(), { 2, 1, 1 }, 1e-9)
  assert_near(unsorted:imag():totable(), { 1, 3, 2 }, 1e-9)
  local single = complex_from({ 7 }, { 8 })
  assert_true(numlua.unique(single):is_complex())
  assert_shape(numlua.unique(single), { 1 })
end)

test("complex set helpers use lexicographic unique results", function()
  local a = complex_from({ 1, 2, 3 }, { 4, 1, 4 })
  local b = complex_from({ 2, 4 }, { 1, 4 })
  local common = numlua.intersect1d(a, b)
  assert_true(common:is_complex())
  assert_shape(common, { 1 })
  assert_near(common:real():get(1), 2, 1e-9)
  assert_near(common:imag():get(1), 1, 1e-9)
  local union = numlua.union1d(a, b)
  assert_true(union:is_complex())
  assert_shape(union, { 4 })
  assert_near(union:real():totable(), { 1, 2, 3, 4 }, 1e-9)
  assert_near(union:imag():totable(), { 4, 1, 4, 4 }, 1e-9)
  local difference = numlua.setdiff1d(a, b)
  assert_true(difference:is_complex())
  assert_shape(difference, { 2 })
  assert_near(difference:real():totable(), { 1, 3 }, 1e-9)
  local symmetric = numlua.setxor1d(a, b)
  assert_shape(symmetric, { 3 })
  assert_near(symmetric:real():totable(), { 1, 3, 4 }, 1e-9)
  assert_true(numlua.isin(a, b):totable()[2])
  assert_true(numlua.in1d(a, b):totable()[2])
end)
