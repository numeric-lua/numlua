--
-- Multi-operand einsum/path, poly1d complex, info/source/lookfor.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_vector(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("einsum contracts three or more operands and implicit outputs",
  function()
    local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })
    local b = numlua.array({ { 0, 1 }, { 1, 0 } }, { dtype = "float64" })
    local c = numlua.array({ { 2, 0 }, { 0, 3 } }, { dtype = "float64" })
    local product = numlua.einsum("ij,jk,kl->il", a, b, c)
    local expected = a:matmul(b):matmul(c)
    assert_near(product:totable(), expected:totable(), 1e-9)
    local implicit = numlua.einsum("ij,jk,kl", a, b, c)
    assert_near(implicit:totable(), expected:totable(), 1e-9)
    local d = numlua.array({ { 1, 0 }, { 0, 1 } }, { dtype = "float64" })
    local four = numlua.einsum("ij,jk,kl,lm->im", a, b, c, d)
    assert_near(four:totable(), expected:totable(), 1e-9)
    local trace_product = numlua.einsum("ii,ij,jk->k", a, b, c)
    assert_shape(trace_product, { 2 })
    local ca = torch.complex(torch.tensor({ { 1, 2 }, { 3, 4 } },
      { dtype = "float64" }), torch.tensor({ { 0, 1 }, { 1, 0 } },
      { dtype = "float64" }))
    local complex_product = numlua.einsum("ij,jk,kl->il", ca, ca, ca)
    assert_true(complex_product:is_complex())
    assert_shape(complex_product, { 2, 2 })
    assert_error(function()
      numlua.einsum("ij,jk", a)
    end, "input subscripts")
    assert_error(function()
      numlua.einsum("ij,jk,kl->iz", a, b, c)
    end, "output label")
  end)

test("einsum_path reports paths for arbitrary operand counts", function()
  local a = numlua.zeros(2, 2)
  local path, info = numlua.einsum_path("ij,jk,kl->il", a, a, a)
  assert_eq(#path, 2)
  assert_eq(path[1][1], 1)
  assert_eq(path[1][2], 2)
  assert_eq(path[2][2], 3)
  assert_true(info:find("contract 3 operands", 1, true) ~= nil)
  local four_path, four_info = numlua.einsum_path("ij,jk,kl,lm->im",
    a, a, a, a)
  assert_eq(#four_path, 3)
  assert_true(four_info:find("contract 4 operands", 1, true) ~= nil)
  local implicit = numlua.einsum_path("ij,jk,kl", a, a, a)
  assert_eq(#implicit, 2)
  assert_error(function()
    numlua.einsum_path("ij,jk,kl->il", a, a)
  end, "input subscripts")
  assert_error(function()
    numlua.einsum_path("ij->ij", a, "nope")
  end, "optimize")
end)

test("poly1d preserves complex dtypes through construction and algebra",
  function()
    local coefficients = complex_vector({ 1, 2, 3 }, { 4, 5, 6 })
    local polynomial = numlua.poly1d(coefficients)
    assert_eq(polynomial._c:dtype(), "complex128")
    assert_true(polynomial._c:is_complex())
    local value = polynomial(0.5)
    assert_true(value:is_complex())
    local expected = numlua.polyval(coefficients, 0.5)
    assert_near(value:real():item(), expected:real():item(), 1e-9)
    assert_near(value:imag():item(), expected:imag():item(), 1e-9)
    local sum = polynomial + polynomial
    assert_true(sum._c:is_complex())
    local product = polynomial * polynomial
    assert_true(product._c:is_complex())
    local power = polynomial ^ 2
    assert_true(power._c:is_complex())
    assert_near(power._c:real():totable(), product._c:real():totable(), 1e-9)
    local derivative = polynomial:deriv()
    assert_true(derivative._c:is_complex())
    local integral = polynomial:integ(1, complex_vector({ 1 }, { 2 }):get(1))
    assert_true(integral._c:is_complex())
    local roots = numlua.array({ 1, -1 }, { dtype = "float64" })
    local from_roots = numlua.poly1d(complex_vector({ 1, -1 }, { 1, 1 }),
      true)
    assert_true(from_roots._c:is_complex())
    assert_shape(from_roots._c, { 3 })
    local single = numlua.poly1d(complex_vector({ 2, 3 }, { 4, 5 },
      "float32"))
    assert_eq(single._c:dtype(), "complex64")
  end)

test("poly1d complex string/equality helpers work", function()
  local a = numlua.poly1d(complex_vector({ 1, 2 }, { 3, -4 }))
  local b = numlua.poly1d(complex_vector({ 1, 2 }, { 3, -4 }))
  local c = numlua.poly1d(complex_vector({ 1, 2 }, { 3, 5 }))
  assert_true(a == b)
  assert_true(a ~= c)
  local text = tostring(a)
  assert_true(text:find("j", 1, true) ~= nil)
  assert_true(text:find("-4j", 1, true) ~= nil)
  local real_zero = numlua.poly1d(complex_vector({ 1, 2 }, { 0, 0 }))
  assert_true(real_zero == numlua.poly1d({ 1, 2 }))
end)

test("info, source, and lookfor compatibility helpers work", function()
  local output = {}
  function output:write(value) self[#self + 1] = value end
  assert_eq(numlua.info(numlua.array({ 1, 2 }), nil, output), nil)
  local text = table.concat(output)
  assert_true(text:find("tensor", 1, true) ~= nil)
  assert_true(text:find("dtype: float32", 1, true) ~= nil)
  assert_true(text:find("shape: 2", 1, true) ~= nil)
  output = {}
  function output:write(value) self[#self + 1] = value end
  local sample = function(value) return value + 1 end
  assert_eq(numlua.source(sample, output), nil)
  assert_true(#table.concat(output) > 0)
  assert_error(function()
    numlua.info(numlua.zeros(1), -1)
  end, "positive")
  local matches = numlua.lookfor("complex")
  assert_true(#matches > 0)
  assert_eq(type(matches), "table")
  local found_complex = false
  for index = 1, #matches do
    if matches[index].name == "complex64" or matches[index].name == "complex128" then
      found_complex = true
    end
  end
  assert_true(found_complex)
  assert_error(function() numlua.lookfor("") end, "non-empty")
  assert_error(function() numlua.lookfor("x", 5) end, "table")
end)
