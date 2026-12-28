--
-- Complex lexsort, bincount weights, polyfit, polynomial polyval/fromroots.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("lexsort supports complex keys lexicographically", function()
  local primary = complex_from({ 2, 1, 1 }, { 0, 9, 2 })
  local secondary = complex_from({ 1, 5, 3 }, { 0, 1, 2 })
  local order = numlua.lexsort({ secondary, primary })
  assert_eq(order:dtype(), "int64")
  assert_tensor(order, { 3, 2, 1 })
  local matrix_key = complex_from({ { 2, 1 }, { 3, 2 } },
    { { 0, 0 }, { 0, 0 } })
  local axis_order = numlua.lexsort({ matrix_key }, 2)
  assert_shape(axis_order, { 2, 2 })
  assert_tensor(axis_order, { { 2, 1 }, { 2, 1 } })
end)

test("bincount supports complex weights", function()
  local input = numlua.array({ 1, 2, 1, 2 }, { dtype = "int64" })
  local weights = complex_from({ 1, 2, 3, 4 }, { 5, 6, 7, 8 })
  local counts = numlua.bincount(input, weights)
  assert_true(counts:is_complex())
  assert_eq(counts:dtype(), "complex128")
  assert_shape(counts, { 3 })
  assert_near(counts:real():totable(), { 0, 4, 6 }, 1e-9)
  assert_near(counts:imag():totable(), { 0, 12, 14 }, 1e-9)
  local padded = numlua.bincount(input, weights, 4)
  assert_shape(padded, { 4 })
  assert_near(padded:real():totable(), { 0, 4, 6, 0 }, 1e-9)
  local single = numlua.bincount(input, complex_from({ 1, 2, 3, 4 },
    { 1, 1, 1, 1 }, "float32"))
  assert_eq(single:dtype(), "complex64")
  assert_error(function()
    numlua.bincount(numlua.array({ -1 }, { dtype = "int64" }),
      complex_from({ 1 }, { 1 }))
  end, "non-negative")
  assert_error(function()
    numlua.bincount(input, weights, -1)
  end, "minlength")
end)

test("polyfit supports complex y and weights", function()
  local x = numlua.array({ 0, 1, 2 }, { dtype = "float64" })
  local y = complex_from({ 1, 3, 5 }, { 2, 4, 6 })
  local coefficients = numlua.polyfit(x, y, 1)
  assert_true(coefficients:is_complex())
  assert_eq(coefficients:dtype(), "complex128")
  -- descending: (2+2j) x + (1+2j)
  assert_near(coefficients:real():totable(), { 2, 1 }, 1e-9)
  assert_near(coefficients:imag():totable(), { 2, 2 }, 1e-9)
  local weighted = numlua.polyfit(x, y, 1, nil, nil,
    numlua.array({ 1, 2, 1 }, { dtype = "float64" }))
  assert_true(weighted:is_complex())
  local full_coef, residuals, rank, singular = numlua.polyfit(x, y, 1,
    nil, true)
  assert_true(full_coef:is_complex())
  assert_eq(rank:item(), 2)
  assert_near(residuals:item(), 0, 1e-9)
  assert_shape(singular, { 2 })
end)

test("polynomial.polynomial.polyval supports complex inputs", function()
  local coeffs = complex_from({ 1, 2, 3 }, { 0, 1, 0 })
  local at_two = numlua.polynomial.polynomial.polyval(2, coeffs)
  assert_true(at_two:is_complex())
  assert_near(at_two:real():item(), 17, 1e-9)
  assert_near(at_two:imag():item(), 2, 1e-9)
  local point = complex_from({ 2 }, { 1 })
  local at_complex = numlua.polynomial.polynomial.polyval(point, coeffs)
  assert_true(at_complex:is_complex())
  assert_near(at_complex:real():get(1), 13, 1e-9)
  assert_near(at_complex:imag():get(1), 16, 1e-9)
  local vector = numlua.polynomial.polynomial.polyval(
    point, { 1, 2 }, true)
  assert_true(vector:is_complex())
  assert_near(vector:real():get(1), 5, 1e-9)
  assert_near(vector:imag():get(1), 2, 1e-9)
end)

test("polynomial.polynomial.polyvalfromroots supports complex values", function()
  local roots = complex_from({ 1, -1 }, { 1, -1 })
  local at_zero = numlua.polynomial.polynomial.polyvalfromroots(0, roots)
  assert_true(at_zero:is_complex())
  -- (0-(1+i))*(0-(-1-i)) = (-1-i)*(1+i) = -2i
  assert_near(at_zero:real():item(), 0, 1e-9)
  assert_near(at_zero:imag():item(), -2, 1e-9)
  local point = complex_from({ 2 }, { 0 })
  local value = numlua.polynomial.polynomial.polyvalfromroots(point, roots)
  assert_true(value:is_complex())
  assert_near(value:real():get(1), 4, 1e-9)
  assert_near(value:imag():get(1), -2, 1e-9)
  local empty = numlua.polynomial.polynomial.polyvalfromroots(point,
    numlua.array({}, { dtype = "complex128" }))
  assert_true(empty:is_complex())
  assert_near(empty:real():get(1), 1, 1e-9)
end)
