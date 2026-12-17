--
-- Additional NumPy windows boxcar/triang/cosine/blackmanharris/barthann.
--

local numlua = require("numlua")

test("boxcar returns ones", function()
  assert_tensor(numlua.boxcar(4), { 1, 1, 1, 1 })
  assert_shape(numlua.boxcar(0), { 0 })
end)

test("triang handles even and odd lengths", function()
  assert_near(numlua.triang(4):totable(), { 0.25, 0.75, 0.75, 0.25 }, 1e-9)
  assert_near(numlua.triang(5):totable(),
    { 1 / 3, 2 / 3, 1, 2 / 3, 1 / 3 }, 1e-9)
end)

test("cosine matches sine-squared shape", function()
  assert_near(numlua.cosine(5):totable(), { 0, math.sqrt(2) / 2, 1,
    math.sqrt(2) / 2, 0 }, 1e-9)
end)

test("blackmanharris endpoints and center", function()
  local window = numlua.blackmanharris(5)
  assert_near(window:get(1), 6e-5, 1e-9)
  assert_near(window:get(3), 1, 1e-9)
  assert_near(window:get(5), 6e-5, 1e-9)
end)

test("barthann endpoints and center", function()
  local window = numlua.barthann(5)
  assert_near(window:get(1), 0, 1e-9)
  assert_near(window:get(3), 1, 1e-9)
  assert_tensor(numlua.barthann(1), { 1 })
end)
