--
-- convolve/correlate, i0, nextafter, and spacing.
--

local numlua = require("numlua")

test("convolve supports full/same/valid modes", function()
  local a = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  local b = numlua.array({ 1, 1 }, { dtype = "int64" })
  assert_tensor(numlua.convolve(a, b), { 1, 3, 5, 3 })
  assert_tensor(numlua.convolve(a, b, "same"), { 1, 3, 5 })
  assert_tensor(numlua.convolve(a, b, "valid"), { 3, 5 })
  assert_error(function() numlua.convolve(a, b, "bad") end, "mode")
end)

test("correlate reverses the second operand", function()
  local a = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  local b = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.correlate(a, b), { 2, 5, 8, 3 })
  assert_tensor(numlua.correlate(a, b, "valid"), { 5, 8 })
end)

test("i0 evaluates the modified Bessel function", function()
  assert_eq(numlua.i0(0):item(), 1)
  assert_near(numlua.i0(1):item(), 1.2660658777520084, 1e-7)
  assert_near(numlua.i0(-1):item(), 1.2660658777520084, 1e-7)
  assert_eq(numlua.i0(numlua.array({ 1 }, { dtype = "int32" })):dtype(),
    "float32")
end)

test("nextafter returns adjacent doubles", function()
  assert_eq(numlua.nextafter(1, 2), 1 + 2 ^ -52)
  assert_eq(numlua.nextafter(1, 0), 1 - 2 ^ -53)
  assert_eq(numlua.nextafter(0, 1), 2 ^ -1074)
  assert_eq(numlua.nextafter(-1, 0), -1 + 2 ^ -53)
  assert_eq(numlua.nextafter(2, 2), 2)
end)

test("spacing reports adjacent-double distance", function()
  assert_eq(numlua.spacing(1), 2 ^ -52)
  assert_eq(numlua.spacing(-1), -(2 ^ -52))
  assert_eq(numlua.spacing(0), 2 ^ -1074)
  assert_error(function() numlua.spacing("1") end, "number")
end)
