--
-- NumPy financial helpers fv/pv/pmt/nper/npv.
--

local numlua = require("numlua")

test("fv and pv match known values", function()
  assert_near(numlua.fv(0.05, 10, -100, -1000):item(),
    2886.683880332326, 1e-6)
  assert_near(numlua.pv(0.05, 10, -100, 0):item(),
    772.1734929184817, 1e-6)
  assert_near(numlua.fv(0, 10, -100, -1000):item(), 2000, 1e-9)
end)

test("pmt matches known values", function()
  assert_near(numlua.pmt(0.05, 10, 1000, 0):item(),
    -129.5045749654566, 1e-6)
  assert_near(numlua.pmt(0, 10, 1000, 0):item(), -100, 1e-9)
end)

test("nper matches known values", function()
  assert_near(numlua.nper(0.05, -100, 1000, 0):item(),
    14.206699082890461, 1e-6)
  assert_near(numlua.nper(0, -100, 1000, 0):item(), 10, 1e-9)
end)

test("npv computes discounted cash flows", function()
  assert_near(numlua.npv(0.1, { -100, 60, 60 }):item(),
    3.7565740045078755, 1e-6)
  assert_near(numlua.npv({ 0, 0.1 }, { -100, 60, 60 }):get(1),
    20, 1e-6)
end)

test("financial helpers accept tables", function()
  assert_near(numlua.fv({ 0 }, { 10 }, { -100 }, { -1000 }):get(1),
    2000, 1e-6)
end)
