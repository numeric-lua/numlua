--
-- Chebyshev roots/weight/Gauss/interpolate/constants.
--

local numlua = require("numlua")
local cheb = numlua.polynomial.chebyshev

test("chebroots converts to the monomial basis", function()
  local roots = cheb.chebroots({ -1, 0, 1 }):totable()
  table.sort(roots)
  assert_near(roots, { -1, 1 }, 1e-6)
  local linear = cheb.chebroots({ 0, 1 }):totable()
  assert_near(linear[1], 0, 1e-6)
end)

test("chebweight returns the Chebyshev weight", function()
  assert_near(cheb.chebweight(0):item(), 1, 1e-9)
  assert_near(cheb.chebweight(0.6):item(), 1.25, 1e-9)
  assert_near(cheb.chebweight({ -0.6, 0.6 }):totable(), { 1.25, 1.25 },
    1e-9)
end)

test("chebgauss returns Gauss-Chebyshev nodes and weights", function()
  local nodes, weights = cheb.chebgauss(2)
  local root2 = math.sqrt(2) / 2
  assert_near(nodes:totable(), { root2, -root2 }, 1e-9)
  assert_near(weights:totable(), { math.pi / 2, math.pi / 2 }, 1e-9)
  assert_error(function() cheb.chebgauss(0) end, "positive integer")
end)

test("chebinterpolate recovers a degree-2 series", function()
  local function f(x)
    local values = {}
    for index = 1, x:numel() do
      values[index] = cheb.chebval(x:get(index), { 1, 2, 3 }):item()
    end
    return numlua.array(values, { dtype = "float64" })
  end
  assert_near(cheb.chebinterpolate(f, 2):totable(), { 1, 2, 3 }, 1e-9)
  local cubic = cheb.chebinterpolate(function(x) return x:pow(3) end, 2)
  assert_near(cubic:totable(), { 0, 0.75, 0 }, 1e-9)
end)

test("chebbasis constants", function()
  assert_tensor(cheb.chebdomain, { -1, 1 })
  assert_tensor(cheb.chebzero, { 0 })
  assert_tensor(cheb.chebone, { 1 })
  assert_tensor(cheb.chebx, { 0, 1 })
end)
