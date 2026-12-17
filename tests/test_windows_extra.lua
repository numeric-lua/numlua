--
-- Windows parzen/nuttall/bohman/flattop/exponential.
--

local numlua = require("numlua")

test("parzen matches piecewise definition", function()
  assert_near(numlua.parzen(4):totable(),
    { 0.03125, 0.71875, 0.71875, 0.03125 }, 1e-9)
  assert_tensor(numlua.parzen(1), { 1 })
end)

test("nuttall endpoints and center", function()
  local window = numlua.nuttall(5)
  assert_near(window:get(1), 0, 1e-9)
  assert_near(window:get(3), 1, 1e-9)
end)

test("bohman endpoints and center", function()
  local window = numlua.bohman(5)
  assert_near(window:get(1), 0, 1e-9)
  assert_near(window:get(3), 1, 1e-9)
  assert_near(window:get(5), 0, 1e-9)
end)

test("flattop endpoints and center", function()
  local window = numlua.flattop(5)
  assert_near(window:get(1), -0.000421051, 1e-8)
  assert_near(window:get(3), 1, 1e-8)
end)

test("exponential supports center and tau", function()
  assert_near(numlua.exponential(3):totable(),
    { math.exp(-1), 1, math.exp(-1) }, 1e-9)
  assert_near(numlua.exponential(3, 0, 1):totable(),
    { 1, math.exp(-1), math.exp(-2) }, 1e-9)
  assert_error(function() numlua.exponential(3, 1, 0) end, "tau")
end)
