--
-- Complex roots/fromroots support for polynomial basis classes.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function sorted_parts(tensor)
  local sorted = numlua.sort(tensor)
  return sorted:real():totable(), sorted:imag():totable()
end

local function check_basis(roots_fn, fromroots_fn)
  local roots = complex_from({ 1, -1 }, { 1, 2 })
  local coefficients = fromroots_fn(roots)
  assert_true(coefficients:is_complex())
  assert_eq(coefficients:dtype(), "complex128")
  local recovered = roots_fn(coefficients)
  assert_true(recovered:is_complex())
  assert_eq(recovered:dtype(), "complex128")
  assert_shape(recovered, { 2 })
  local expected_real, expected_imag = sorted_parts(roots)
  local actual_real, actual_imag = sorted_parts(recovered)
  assert_near(actual_real, expected_real, 1e-6)
  assert_near(actual_imag, expected_imag, 1e-6)
  local empty = torch.complex(
    torch.tensor({}, { dtype = "float64" }),
    torch.tensor({}, { dtype = "float64" }))
  local empty_poly = fromroots_fn(empty)
  assert_true(empty_poly:is_complex())
  assert_shape(empty_poly, { 1 })
  assert_near(empty_poly:real():get(1), 1, 1e-9)
  local identity = roots_fn(complex_from({ 2 }, { 5 }))
  assert_true(identity:is_complex())
  assert_shape(identity, { 0 })
  local matrix = torch.complex(
    torch.tensor({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
    torch.tensor({ { 1, 0 }, { 0, 1 } }, { dtype = "float64" }))
  assert_error(function() fromroots_fn(matrix) end, "1-D")
  assert_error(function() roots_fn(matrix) end, "1-D")
end

test("Chebyshev complex roots/fromroots", function()
  check_basis(numlua.polynomial.chebyshev.chebroots,
    numlua.polynomial.chebyshev.chebfromroots)
end)

test("Legendre complex roots/fromroots", function()
  check_basis(numlua.polynomial.legendre.legroots,
    numlua.polynomial.legendre.legfromroots)
end)

test("Hermite complex roots/fromroots", function()
  check_basis(numlua.polynomial.hermite.hermroots,
    numlua.polynomial.hermite.hermfromroots)
end)

test("HermiteE complex roots/fromroots", function()
  check_basis(numlua.polynomial.hermite_e.hermeroots,
    numlua.polynomial.hermite_e.hermefromroots)
end)

test("Laguerre complex roots/fromroots", function()
  check_basis(numlua.polynomial.laguerre.lagroots,
    numlua.polynomial.laguerre.lagfromroots)
end)
