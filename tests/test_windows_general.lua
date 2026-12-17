--
-- Gaussian/general windows and euler_gamma constant.
--

local numlua = require("numlua")

test("gaussian matches expected samples", function()
  assert_near(numlua.gaussian(5, 1):totable(),
    { math.exp(-2), math.exp(-0.5), 1, math.exp(-0.5), math.exp(-2) },
    1e-9)
  assert_tensor(numlua.gaussian(1, 2), { 1 })
end)

test("general_gaussian reduces to gaussian at p=1", function()
  assert_near(numlua.general_gaussian(5, 1, 1):totable(),
    numlua.gaussian(5, 1):totable(), 1e-9)
  assert_error(function() numlua.general_gaussian(5, 0, 1) end, "p")
end)

test("general_cosine matches blackman coefficients", function()
  assert_near(numlua.general_cosine(5, { 0.42, -0.5, 0.08 }):totable(),
    numlua.blackman(5):totable(), 1e-9)
end)

test("general_hamming matches hamming alpha", function()
  assert_near(numlua.general_hamming(5, 0.54):totable(),
    numlua.hamming(5):totable(), 1e-9)
end)

test("general windows support non-symmetric mode and euler_gamma", function()
  local sym = numlua.general_cosine(4, { 0.5, 0.5 }, true)
  local asym = numlua.general_cosine(4, { 0.5, 0.5 }, false)
  assert_tensor(sym, { 1, 0.25, 0.25, 1 })
  assert_true(asym:get(1) ~= sym:get(2))
  assert_near(numlua.euler_gamma, 0.5772156649015329, 1e-15)
end)
