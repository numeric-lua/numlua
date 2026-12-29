--
-- Complex polyfromroots, chebinterpolate, and line helpers.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function complex_scalar(real, imag)
  return complex_from(real, imag)
end

test("polynomial.polynomial.polyfromroots supports complex roots", function()
  local roots = complex_from({ 1, -1 }, { 1, 2 })
  local coefficients = numlua.polynomial.polynomial.polyfromroots(roots)
  assert_true(coefficients:is_complex())
  assert_eq(coefficients:dtype(), "complex128")
  assert_shape(coefficients, { 3 })
  assert_near(coefficients:real():totable(), { -3, 0, 1 }, 1e-9)
  assert_near(coefficients:imag():totable(), { 1, -3, 0 }, 1e-9)
  local empty = numlua.polynomial.polynomial.polyfromroots(
    torch.complex(torch.tensor({}, { dtype = "float64" }),
      torch.tensor({}, { dtype = "float64" })))
  assert_true(empty:is_complex())
  assert_shape(empty, { 1 })
  assert_near(empty:real():get(1), 1, 1e-9)
  local matrix = complex_from({ { 1, 2 }, { 3, 4 } },
    { { 1, 0 }, { 0, 1 } })
  assert_error(function()
    numlua.polynomial.polynomial.polyfromroots(matrix)
  end, "1-D")
end)

test("chebinterpolate supports complex function values", function()
  local function values(x)
    return torch.complex(x:add(1), x:mul(2):add(3))
  end
  local coefficients = numlua.polynomial.chebyshev.chebinterpolate(values, 1)
  assert_true(coefficients:is_complex())
  assert_eq(coefficients:dtype(), "complex128")
  assert_shape(coefficients, { 2 })
  assert_near(coefficients:real():totable(), { 1, 1 }, 1e-9)
  assert_near(coefficients:imag():totable(), { 3, 2 }, 1e-9)
  local constant = numlua.polynomial.chebyshev.chebinterpolate(
    function() return complex_scalar(2, 5) end, 0)
  assert_true(constant:is_complex())
  assert_shape(constant, { 1 })
  assert_near(constant:real():get(1), 2, 1e-9)
  assert_near(constant:imag():get(1), 5, 1e-9)
  assert_error(function()
    numlua.polynomial.chebyshev.chebinterpolate(values, -1)
  end, "non-negative")
end)

test("polynomial.polynomial.polyline supports complex scalars", function()
  local line = numlua.polynomial.polynomial.polyline(
    complex_scalar(1, 2), complex_scalar(3, 4))
  assert_true(line:is_complex())
  assert_eq(line:dtype(), "complex128")
  assert_shape(line, { 2 })
  assert_near(line:real():totable(), { 1, 3 }, 1e-9)
  assert_near(line:imag():totable(), { 2, 4 }, 1e-9)
  local constant = numlua.polynomial.polynomial.polyline(
    complex_scalar(1, 2), complex_scalar(0, 0))
  assert_true(constant:is_complex())
  assert_shape(constant, { 1 })
  assert_near(constant:real():get(1), 1, 1e-9)
  assert_near(constant:imag():get(1), 2, 1e-9)
  local real_line = numlua.polynomial.polynomial.polyline(1, 2)
  assert_true(not real_line:is_complex())
  assert_error(function()
    numlua.polynomial.polynomial.polyline(complex_scalar(0 / 0, 1), 1)
  end, "finite")
end)

test("Chebyshev/Legendre line helpers support complex scalars", function()
  for _, line_fn in ipairs({
    numlua.polynomial.chebyshev.chebline,
    numlua.polynomial.legendre.legline,
  }) do
    local line = line_fn(complex_scalar(1, 2), complex_scalar(3, 4))
    assert_true(line:is_complex())
    assert_near(line:real():totable(), { 1, 3 }, 1e-9)
    assert_near(line:imag():totable(), { 2, 4 }, 1e-9)
    local constant = line_fn(complex_scalar(1, 2), complex_scalar(0, 0))
    assert_true(constant:is_complex())
    assert_shape(constant, { 1 })
    assert_error(function() line_fn(complex_scalar(1, 2), "bad") end,
      "finite")
  end
end)

test("Hermite/HermiteE/Laguerre line helpers support complex scalars", function()
  local off = complex_scalar(1, 2)
  local scl = complex_scalar(3, 4)
  local herm = numlua.polynomial.hermite.hermline(off, scl)
  assert_true(herm:is_complex())
  assert_near(herm:real():totable(), { 1, 1.5 }, 1e-9)
  assert_near(herm:imag():totable(), { 2, 2 }, 1e-9)
  local herme = numlua.polynomial.hermite_e.hermeline(off, scl)
  assert_true(herme:is_complex())
  assert_near(herme:real():totable(), { 1, 3 }, 1e-9)
  assert_near(herme:imag():totable(), { 2, 4 }, 1e-9)
  local lag = numlua.polynomial.laguerre.lagline(off, scl)
  assert_true(lag:is_complex())
  assert_near(lag:real():totable(), { 4, -3 }, 1e-9)
  assert_near(lag:imag():totable(), { 6, -4 }, 1e-9)
  local zero_lag = numlua.polynomial.laguerre.lagline(off,
    complex_scalar(0, 0))
  assert_shape(zero_lag, { 1 })
  assert_near(zero_lag:real():get(1), 1, 1e-9)
  assert_near(zero_lag:imag():get(1), 2, 1e-9)
  assert_error(function()
    numlua.polynomial.laguerre.lagline(1, complex_scalar(0, 0 / 0))
  end, "finite")
end)
