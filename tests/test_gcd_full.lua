--
-- gcd/lcm for tables and full integer dtypes.
--

local numlua = require("numlua")

test("gcd accepts tables and scalars", function()
  assert_tensor(numlua.gcd({ 12, 0 }, { 18, 5 }), { 6, 5 })
  assert_eq(numlua.gcd(12, 18):item(), 6)
end)

test("gcd preserves int32 and int64", function()
  local a32 = numlua.array({ 12, 0 }, { dtype = "int32" })
  local b32 = numlua.array({ 18, 5 }, { dtype = "int32" })
  local g32 = numlua.gcd(a32, b32)
  assert_tensor(g32, { 6, 5 })
  assert_dtype(g32, "int32")
  local a64 = numlua.array({ 12, 0 }, { dtype = "int64" })
  local b64 = numlua.array({ 18, 5 }, { dtype = "int64" })
  local g64 = numlua.gcd(a64, b64)
  assert_tensor(g64, { 6, 5 })
  assert_dtype(g64, "int64")
end)

test("lcm accepts tables and scalars", function()
  assert_tensor(numlua.lcm({ 12, 0 }, { 18, 5 }), { 36, 0 })
  assert_eq(numlua.lcm(12, 18):item(), 36)
end)

test("lcm preserves int32 and int64", function()
  local a32 = numlua.array({ 12, 0 }, { dtype = "int32" })
  local b32 = numlua.array({ 18, 5 }, { dtype = "int32" })
  local l32 = numlua.lcm(a32, b32)
  assert_tensor(l32, { 36, 0 })
  assert_dtype(l32, "int32")
  local a64 = numlua.array({ 12, 0 }, { dtype = "int64" })
  local b64 = numlua.array({ 18, 5 }, { dtype = "int64" })
  local l64 = numlua.lcm(a64, b64)
  assert_tensor(l64, { 36, 0 })
  assert_dtype(l64, "int64")
end)

test("gcd/lcm promote mixed dtypes and validate", function()
  local mixed = numlua.gcd(numlua.array({ 12 }, { dtype = "uint8" }),
    numlua.array({ 18 }, { dtype = "int16" }))
  assert_dtype(mixed, "int16")
  assert_error(function() numlua.gcd(1.5, 2) end, "integers")
  assert_error(function() numlua.lcm({ "x" }, { 2 }) end, "numeric")
end)
