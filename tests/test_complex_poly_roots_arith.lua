--
-- Complex roots and polynomial coefficient arithmetic (legacy + power basis).
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("roots returns complex roots for real and complex polynomials", function()
  local roots = numlua.roots({ 1, 0, 1 })
  assert_true(roots:is_complex())
  assert_eq(roots:dtype(), "complex128")
  local real_parts = roots:real():abs():totable()
  assert_true(real_parts[1] < 1e-6 and real_parts[2] < 1e-6)
  local imag_parts = roots:imag():abs():totable()
  table.sort(imag_parts)
  assert_near(imag_parts, { 1, 1 }, 1e-6)
  local cubic = numlua.roots({ 1, -1, 1, -1 })
  assert_true(cubic:is_complex())
  local real_cubic = cubic:real():totable()
  local imag_cubic = cubic:imag():totable()
  local has_one = false
  for index = 1, #real_cubic do
    if math.abs(real_cubic[index] - 1) < 1e-5 and
        math.abs(imag_cubic[index]) < 1e-5 then has_one = true end
  end
  assert_true(has_one)
  local complex_poly = numlua.roots(complex_from({ 1, -3, 3 },
    { 0, 0, 1 }))
  assert_true(complex_poly:is_complex())
  assert_eq(complex_poly:dtype(), "complex128")
  local conjugated = numlua.roots(complex_from({ 1, -3, 3 }, { 0, 0, 1 }))
  assert_shape(conjugated, { 2 })
end)

test("legacy polynomial arithmetic preserves complex coefficients", function()
  local a = complex_from({ 1, 2 }, { 10, 20 })
  local b = complex_from({ 3, 4 }, { 30, 40 })
  local added = numlua.polyadd(a, b)
  assert_true(added:is_complex())
  assert_near(added:real():totable(), { 4, 6 }, 1e-9)
  assert_near(added:imag():totable(), { 40, 60 }, 1e-9)
  local subtracted = numlua.polysub(a, b)
  assert_true(subtracted:is_complex())
  assert_near(subtracted:real():totable(), { -2, -2 }, 1e-9)
  assert_near(subtracted:imag():totable(), { -20, -20 }, 1e-9)
  local i = complex_from({ 0 }, { 1 })
  local square = numlua.polymul(i, i)
  assert_true(square:is_complex())
  assert_near(square:real():get(1), -1, 1e-9)
  assert_near(square:imag():get(1), 0, 1e-9)
  local dividend = complex_from({ 1, 0, 1 }, { 0, 0, 0 })
  local divisor = complex_from({ 1, 1 }, { 0, 0 })
  local quotient, remainder = numlua.polydiv(dividend, divisor)
  assert_true(quotient:is_complex())
  assert_true(remainder:is_complex())
  assert_near(quotient:real():totable(), { 1, -1 }, 1e-9)
  assert_near(remainder:real():totable(), { 2 }, 1e-9)
  local derivative = numlua.polyder(complex_from({ 3, 2, 1 },
    { 0, 1, 0 }))
  assert_true(derivative:is_complex())
  assert_near(derivative:real():totable(), { 6, 2 }, 1e-9)
  assert_near(derivative:imag():totable(), { 0, 1 }, 1e-9)
  local integrated = numlua.polyint(complex_from({ 2, 4 },
    { 0, 2 }))
  assert_true(integrated:is_complex())
  assert_near(integrated:real():totable(), { 1, 4, 0 }, 1e-9)
  assert_near(integrated:imag():totable(), { 0, 2, 0 }, 1e-9)
  local built = numlua.poly(complex_from({ 0, 0 }, { 1, -1 }))
  assert_true(built:is_complex())
  assert_near(built:real():totable(), { 1, 0, 1 }, 1e-9)
  assert_near(built:imag():totable(), { 0, 0, 0 }, 1e-9)
end)

test("polynomial.polynomial add/mul/trim helpers support complex values", function()
  local a = complex_from({ 1, 2 }, { 3, 4 })
  local b = complex_from({ 2, 1 }, { 0, 1 })
  local added = numlua.polynomial.polynomial.polyadd(a, b)
  assert_true(added:is_complex())
  assert_near(added:real():totable(), { 3, 3 }, 1e-9)
  assert_near(added:imag():totable(), { 3, 5 }, 1e-9)
  local sub = numlua.polynomial.polynomial.polysub(a, b)
  assert_near(sub:real():totable(), { -1, 1 }, 1e-9)
  assert_near(sub:imag():totable(), { 3, 3 }, 1e-9)
  local multiplied = numlua.polynomial.polynomial.polymul(
    complex_from({ 1 }, { 1 }), complex_from({ 1 }, { 1 }))
  assert_true(multiplied:is_complex())
  assert_near(multiplied:real():totable(), { 0 }, 1e-9)
  assert_near(multiplied:imag():totable(), { 2 }, 1e-9)
  local multiplied_x = numlua.polynomial.polynomial.polymulx(a)
  assert_true(multiplied_x:is_complex())
  assert_near(multiplied_x:real():totable(), { 0, 1, 2 }, 1e-9)
  assert_near(multiplied_x:imag():totable(), { 0, 3, 4 }, 1e-9)
  local trimmed = numlua.polynomial.polynomial.polytrim(
    complex_from({ 1, 2, 0 }, { 0, 1, 0 }), 0)
  assert_true(trimmed:is_complex())
  assert_shape(trimmed, { 2 })
  assert_near(trimmed:imag():get(2), 1, 1e-9)
end)

test("polynomial.polynomial calculus helpers support complex values", function()
  local c = complex_from({ 1, 2, 3 }, { 1, 0, 2 })
  local derivative = numlua.polynomial.polynomial.polyder(c)
  assert_true(derivative:is_complex())
  assert_near(derivative:real():totable(), { 2, 6 }, 1e-9)
  assert_near(derivative:imag():totable(), { 0, 4 }, 1e-9)
  local scaled = numlua.polynomial.polynomial.polyder(c, 1, 2)
  assert_near(scaled:real():totable(), { 4, 12 }, 1e-9)
  assert_near(scaled:imag():totable(), { 0, 8 }, 1e-9)
  local integrated = numlua.polynomial.polynomial.polyint(
    complex_from({ 2, 4 }, { 0, 2 }))
  assert_true(integrated:is_complex())
  assert_near(integrated:real():totable(), { 0, 2, 2 }, 1e-9)
  assert_near(integrated:imag():totable(), { 0, 0, 1 }, 1e-9)
  local with_constant = numlua.polynomial.polynomial.polyint(c, 1, 5)
  assert_near(with_constant:real():get(1), 5, 1e-9)
  assert_true(with_constant:is_complex())
end)

test("polynomial.polynomial div/pow/roots support complex values", function()
  local quotient, remainder = numlua.polynomial.polynomial.polydiv(
    complex_from({ 1, 0, 1 }, { 0, 0, 0 }),
    complex_from({ 1, 1 }, { 0, 0 }))
  assert_true(quotient:is_complex())
  assert_true(remainder:is_complex())
  assert_near(quotient:real():totable(), { -1, 1 }, 1e-9)
  assert_near(remainder:real():totable(), { 2 }, 1e-9)
  local powered = numlua.polynomial.polynomial.polypow(
    complex_from({ 1, 0 }, { 1, 1 }), 2)
  assert_true(powered:is_complex())
  -- (1+i + i*x)^2 = 2i + (-2+2i)x - x^2
  assert_near(powered:real():totable(), { 0, -2, -1 }, 1e-9)
  assert_near(powered:imag():totable(), { 2, 2, 0 }, 1e-9)
  local roots = numlua.polynomial.polynomial.polyroots(
    complex_from({ 1, 0, 1 }, { 0, 0, 0 }))
  assert_true(roots:is_complex())
  assert_eq(roots:dtype(), "complex128")
  assert_true(roots:real():abs():max():item() < 1e-6)
  local imag = roots:imag():abs():totable()
  table.sort(imag)
  assert_near(imag, { 1, 1 }, 1e-6)
end)
