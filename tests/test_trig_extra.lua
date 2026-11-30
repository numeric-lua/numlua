--
-- Additional trigonometric and hyperbolic ufuncs.
--

local numlua = require("numlua")

test("tan follows ATen-style float promotion", function()
  assert_near(numlua.tan(0):item(), 0, 1e-7)
  assert_near(numlua.tan(math.pi / 4):item(), 1, 1e-7)
  assert_eq(numlua.tan(numlua.array({ 1 }, { dtype = "int32" })):dtype(),
    "float32")
end)

test("asin/arcsin support aliases and domains", function()
  assert_near(numlua.asin(1):item(), math.pi / 2, 1e-7)
  assert_near(numlua.arcsin(0):item(), 0, 1e-7)
  assert_true(numlua.asin(2):item() ~= numlua.asin(2):item())
end)

test("acos/arccos support aliases", function()
  assert_near(numlua.acos(1):item(), 0, 1e-7)
  assert_near(numlua.arccos(0):item(), math.pi / 2, 1e-7)
end)

test("atan/arctan and atan2/arctan2 cover quadrants", function()
  assert_near(numlua.atan(1):item(), math.pi / 4, 1e-7)
  assert_near(numlua.arctan(-1):item(), -math.pi / 4, 1e-7)
  assert_near(numlua.atan2(1, 1):item(), math.pi / 4, 1e-7)
  assert_near(numlua.arctan2(-1, -1):item(), -3 * math.pi / 4, 1e-7)
end)

test("sinh/cosh compute hyperbolic values", function()
  assert_near(numlua.sinh(0):item(), 0, 1e-7)
  assert_near(numlua.cosh(0):item(), 1, 1e-7)
  assert_near(numlua.sinh(1):item(), (math.exp(1) - math.exp(-1)) / 2, 1e-7)
  assert_near(numlua.cosh(1):item(), (math.exp(1) + math.exp(-1)) / 2, 1e-7)
end)
