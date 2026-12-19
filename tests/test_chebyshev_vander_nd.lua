--
-- Chebyshev 2-D/3-D Vandermonde and rank-padded evaluation.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebvander2d builds flattened tensor-product columns", function()
  local v = cheb.chebvander2d({ 1, 2 }, { 3, 4 }, { 1, 1 })
  assert_shape(v, { 2, 4 })
  assert_near(v:totable(), {
    { 1, 3, 1, 3 },
    { 1, 4, 2, 8 },
  }, 1e-9)
end)

test("chebvander2d handles scalar points and validates shapes", function()
  assert_shape(cheb.chebvander2d(1, 1, { 2, 1 }), { 1, 6 })
  assert_error(function()
    cheb.chebvander2d({ 1, 2 }, 1, { 1, 1 })
  end, "same shape")
end)

test("chebvander3d builds flattened tensor-product columns", function()
  local v = cheb.chebvander3d(1, 1, 1, { 1, 1, 1 })
  assert_shape(v, { 1, 8 })
  assert_near(v:totable(), { { 1, 1, 1, 1, 1, 1, 1, 1 } }, 1e-9)
end)

test("chebval2d pads lower-rank coefficients", function()
  local value = cheb.chebval2d({ 0, 1 }, { 0, 1 }, { 1, 2 })
  assert_tensor(value, { 1, 3 })
  assert_near(cheb.chebval2d(1, 1, 5):item(), 5, 1e-9)
end)

test("chebval3d pads lower-rank coefficients", function()
  assert_near(cheb.chebval3d(1, 1, 1, 7):item(), 7, 1e-9)
  local axis = cheb.chebval3d({ 0, 1 }, 0, 0, { 1, 2 })
  assert_tensor(axis, { 1, 3 })
end)
