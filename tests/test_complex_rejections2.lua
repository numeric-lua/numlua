--
-- Complex rejection for max/min and division/remainder helpers.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_tensor(real, imag)
  return torch.complex(torch.tensor(real, { dtype = "float64" }),
    torch.tensor(imag, { dtype = "float64" }))
end

test("maximum and minimum reject complex inputs", function()
  local z = complex_tensor({ { 1, 2 } }, { { 3, 4 } })
  assert_error(function() numlua.maximum(z, 1) end, "complex inputs")
  assert_error(function() numlua.minimum(1, z) end, "complex inputs")
  assert_near(numlua.maximum(2, 3):item(), 3, 1e-9)
  assert_near(numlua.minimum(2, 3):item(), 2, 1e-9)
end)

test("fmax and fmin reject complex inputs", function()
  local z = complex_tensor({ 1 }, { 2 })
  assert_error(function() numlua.fmax(z, 1) end, "complex inputs")
  assert_error(function() numlua.fmin(1, z) end, "complex inputs")
  assert_near(numlua.fmax(0 / 0, 3):item(), 3, 1e-9)
  assert_near(numlua.fmin(0 / 0, 3):item(), 3, 1e-9)
end)

test("remainder, divmod, and floor_divide reject complex inputs", function()
  local z = complex_tensor({ 4 }, { 2 })
  assert_error(function() numlua.remainder(z, 2) end, "complex inputs")
  assert_error(function() numlua.mod(2, z) end, "complex inputs")
  assert_error(function() numlua.divmod(z, 2) end, "complex inputs")
  assert_error(function() numlua.floor_divide(z, 2) end, "complex inputs")
  assert_near(numlua.remainder(7, 3):item(), 1, 1e-9)
  local quotient, rest = numlua.divmod(7, 3)
  assert_near(quotient:item(), 2, 1e-9)
  assert_near(rest:item(), 1, 1e-9)
end)
