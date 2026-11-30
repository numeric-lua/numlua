--
-- fmin/fmax, signbit, divmod, gcd, and lcm.
--

local numlua = require("numlua")

test("fmin/fmax ignore NaNs", function()
  local a = numlua.array({ 1, 0 / 0, 3 }, { dtype = "float64" })
  local b = numlua.array({ 2, 2, 0 / 0 }, { dtype = "float64" })
  assert_tensor(numlua.fmin(a, b), { 1, 2, 3 })
  assert_tensor(numlua.fmax(a, b), { 2, 2, 3 })
  assert_tensor(numlua.fmin(numlua.array({ 3, 1 },
    { dtype = "int32" }), numlua.array({ 2, 4 },
    { dtype = "int32" })), { 2, 1 })
end)

test("signbit detects negative values and negative zero", function()
  assert_tensor(numlua.signbit(numlua.array({ -1.0, 0.0, -0.0, 1.0 },
    { dtype = "float64" })), { true, false, true, false })
  assert_tensor(numlua.signbit(numlua.array({ -2, 2 },
    { dtype = "int32" })), { true, false })
end)

test("divmod returns floor quotient and matching remainder", function()
  local q, r = numlua.divmod(numlua.array({ 7, -7 },
    { dtype = "int32" }), numlua.array({ 3, 3 }, { dtype = "int32" }))
  assert_tensor(q, { 2, -3 })
  assert_tensor(r, { 1, 2 })
  local fq, fr = numlua.divmod(numlua.array({ 7.5, -7.5 },
    { dtype = "float64" }), numlua.array({ 2, 2 }, { dtype = "float64" }))
  assert_tensor(fq, { 3, -4 })
  assert_tensor(fr, { 1.5, 0.5 })
  assert_error(function() numlua.divmod(numlua.array({ 1 },
    { dtype = "int32" }), 0) end, "division by zero")
end)

test("gcd/lcm operate on small integer dtypes", function()
  assert_tensor(numlua.gcd(numlua.array({ 12, 0 },
    { dtype = "int16" }), numlua.array({ 18, 5 },
    { dtype = "int16" })), { 6, 5 })
  assert_tensor(numlua.lcm(numlua.array({ 12, 0 },
    { dtype = "int16" }), numlua.array({ 18, 5 },
    { dtype = "int16" })), { 36, 0 })
  assert_error(function() numlua.gcd(numlua.array({ 1 },
    { dtype = "int32" }), 1) end, "int8/uint8/int16")
end)

test("fmin/fmax and divmod validate dtype boundaries", function()
  assert_error(function() numlua.divmod(numlua.array({ true },
    { dtype = "bool" }), true) end, "boolean")
  assert_error(function() numlua.gcd(1.5, 2) end, "int8/uint8/int16")
end)
