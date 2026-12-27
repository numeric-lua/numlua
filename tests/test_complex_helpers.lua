--
-- Complex-aware real/imag/conj/angle/real_if_close/mean/average/var/std.
--

local numlua = require("numlua")

local function complex_signal()
  return numlua.fft.fft(numlua.array({ 1, 2, 3, 4 },
    { dtype = "float64" }))
end

test("real/imag/conj handle complex and real tensors", function()
  local z = complex_signal()
  local real = numlua.real(z)
  assert_eq(real:dtype(), "float64")
  assert_near(real:totable(), { 10, -2, -2, -2 }, 1e-9)
  local imag = numlua.imag(z)
  assert_eq(imag:dtype(), "float64")
  assert_near(imag:totable(), { 0, 2, 0, -2 }, 1e-9)
  local conjugated = numlua.conj(z)
  assert_true(conjugated:is_complex())
  assert_near(conjugated:imag():totable(), { 0, -2, 0, 2 }, 1e-9)
  assert_eq(conjugated:dtype(), z:dtype())
  local plain = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.real(plain), { 1, 2 })
  assert_eq(numlua.imag(plain):dtype(), "int64")
  assert_tensor(numlua.imag(plain), { 0, 0 })
  assert_eq(numlua.conj(plain), plain)
end)

test("angle computes complex phases", function()
  local z = complex_signal()
  local angles = numlua.angle(z)
  assert_eq(angles:dtype(), "float64")
  local expected = {}
  local re, im = z:real():totable(), z:imag():totable()
  for index = 1, #re do expected[index] = math.atan2(im[index], re[index]) end
  assert_near(angles:totable(), expected, 1e-9)
  local single = numlua.fft.fft(
    numlua.array({ 1, 2 }, { dtype = "float32" }))
  assert_true(numlua.angle(single):dtype() == "float32" or
    numlua.angle(single):dtype() == "float64")
  local real_negative = numlua.array({ -1, 0 }, { dtype = "float64" })
  assert_near(numlua.angle(real_negative):totable(), { math.pi, 0 }, 1e-9)
end)

test("real_if_close drops negligible imaginary parts", function()
  local tiny = numlua.fft.fft(
    numlua.array({ 1, 0, 0, 0 }, { dtype = "float64" }))
  assert_true(tiny:is_complex())
  local dropped = numlua.real_if_close(tiny, 1000)
  assert_eq(dropped:dtype(), "float64")
  assert_near(dropped:totable(), { 1, 1, 1, 1 }, 1e-9)
  local mixed = complex_signal()
  local kept = numlua.real_if_close(mixed, 1000)
  assert_true(kept:is_complex())
  local plain = numlua.array({ 1, 2 }, { dtype = "float64" })
  assert_eq(numlua.real_if_close(plain), plain)
  assert_error(function()
    numlua.real_if_close(mixed, -1)
  end, "non-negative")
end)

test("mean/average preserve complex dtype and values", function()
  local z = complex_signal()
  local mean = numlua.mean(z)
  assert_true(mean:is_complex())
  assert_eq(mean:dtype(), "complex128")
  local expected_real, expected_imag = 0, 0
  local re, im = z:real():totable(), z:imag():totable()
  for index = 1, #re do
    expected_real = expected_real + re[index]
    expected_imag = expected_imag + im[index]
  end
  expected_real, expected_imag = expected_real / #re, expected_imag / #re
  assert_near(mean:real():item(), expected_real, 1e-9)
  assert_near(mean:imag():item(), expected_imag, 1e-9)
  local matrix = numlua.fft.fft(
    numlua.array({ { 1, 2, 3, 4 }, { 4, 3, 2, 1 } },
      { dtype = "float64" }), nil, 2)
  local weights = numlua.array({ 1, 2, 1, 2 }, { dtype = "float64" })
  local weighted = numlua.average(matrix, 2, weights)
  assert_true(weighted:is_complex())
  assert_shape(weighted, { 2 })
  assert_eq(weighted:dtype(), "complex128")
  local weighted_all = numlua.average(matrix, { 1, 2 })
  assert_true(weighted_all:is_complex())
  assert_shape(weighted_all, {})
end)

test("var/std on complex inputs return real squared deviations", function()
  local z = complex_signal()
  local variance = numlua.var(z)
  assert_eq(variance:dtype(), "float64")
  assert_shape(variance, {})
  local mean = numlua.mean(z)
  local difference = z:sub(mean)
  local expected = numlua.describe and 0 or
    difference:abs():pow(2):sum():div(z:numel()):item()
  assert_near(variance:item(), expected, 1e-9)
  local deviation = numlua.std(z)
  assert_eq(deviation:dtype(), "float64")
  assert_near(deviation:item(), math.sqrt(expected), 1e-9)
  local matrix = numlua.fft.fft(
    numlua.array({ { 1, 2, 3, 4 }, { 4, 3, 2, 1 } },
      { dtype = "float64" }), nil, 2)
  local row_var = numlua.var(matrix, 2, false, 0)
  assert_eq(row_var:dtype(), "float64")
  assert_shape(row_var, { 2 })
  local table_var = numlua.var(matrix, { 1, 2 }, true, 0)
  assert_eq(table_var:dtype(), "float64")
  assert_shape(table_var, { 1, 1 })
end)
