--
-- NumPy window functions kaiser/hanning/hamming/blackman/bartlett.
--

local numlua = require("numlua")

test("kaiser handles special cases and symmetry", function()
  assert_shape(numlua.kaiser(0, 5), { 0 })
  assert_tensor(numlua.kaiser(1, 5), { 1 })
  local window = numlua.kaiser(5, 0)
  assert_near(window:totable(), { 1, 1, 1, 1, 1 }, 1e-9)
  local beta_window = numlua.kaiser(5, 5)
  assert_near(beta_window:get(1), beta_window:get(5), 1e-9)
  assert_near(beta_window:get(3), 1, 1e-9)
end)

test("hanning and hamming endpoints", function()
  local hann = numlua.hanning(5)
  assert_near(hann:get(1), 0, 1e-9)
  assert_near(hann:get(3), 1, 1e-9)
  local hamm = numlua.hamming(5)
  assert_near(hamm:get(1), 0.08, 1e-9)
  assert_near(hamm:get(3), 1, 1e-9)
end)

test("blackman and bartlett endpoints", function()
  local black = numlua.blackman(5)
  assert_near(black:get(1), 0, 1e-9)
  assert_near(black:get(3), 1, 1e-9)
  local bart = numlua.bartlett(5)
  assert_near(bart:totable(), { 0, 0.5, 1, 0.5, 0 }, 1e-9)
end)

test("windows handle M=0 and M=1", function()
  assert_shape(numlua.hanning(0), { 0 })
  assert_tensor(numlua.hamming(1), { 1 })
  assert_tensor(numlua.blackman(1), { 1 })
  assert_tensor(numlua.bartlett(1), { 1 })
end)

test("window functions validate lengths", function()
  assert_error(function() numlua.hanning(-1) end, "non-negative")
  assert_error(function() numlua.kaiser(3, 0 / 0) end, "beta")
end)
