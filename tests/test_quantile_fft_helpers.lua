--
-- Remaining quantile methods and real-only FFT helpers.
--

local numlua = require("numlua")

test("inverted_cdf and averaged_inverted_cdf", function()
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.25, nil, nil,
    "inverted_cdf"), 1, 1e-9)
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.25, nil, nil,
    "averaged_inverted_cdf"), 1.5, 1e-9)
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.30, nil, nil,
    "averaged_inverted_cdf"), 2, 1e-9)
end)

test("closest_observation rounds to nearest order statistic", function()
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.37, nil, nil,
    "closest_observation"), 1, 1e-9)
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.4, nil, nil,
    "closest_observation"), 2, 1e-9)
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.75, nil, nil,
    "closest_observation"), 3, 1e-9)
end)

test("fftshift and ifftshift roundtrip even and odd lengths", function()
  assert_tensor(numlua.fft.fftshift({ 1, 2, 3, 4 }), { 3, 4, 1, 2 })
  assert_tensor(numlua.fft.fftshift({ 1, 2, 3 }), { 3, 1, 2 })
  local values = { 1, 2, 3, 4, 5 }
  assert_tensor(numlua.fft.ifftshift(numlua.fft.fftshift(values)), values)
end)

test("fftshift shifts along selected axes", function()
  local result = numlua.fft.fftshift({ { 1, 2 }, { 3, 4 } }, 1)
  assert_tensor(result, { { 3, 4 }, { 1, 2 } })
end)

test("fftfreq and rfftfreq frequency bins", function()
  assert_tensor(numlua.fft.fftfreq(4), { 0, 0.25, -0.5, -0.25 })
  assert_tensor(numlua.fft.fftfreq(5), { 0, 0.2, 0.4, -0.4, -0.2 })
  assert_tensor(numlua.fft.rfftfreq(4), { 0, 0.25, 0.5 })
  assert_error(function() numlua.fft.fftfreq(0) end, "positive integer")
end)
