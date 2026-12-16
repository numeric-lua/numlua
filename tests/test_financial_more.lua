--
-- Financial helpers ipmt/ppmt/irr/mirr/rate.
--

local numlua = require("numlua")

test("ipmt and ppmt match periods", function()
  assert_near(numlua.ipmt(0.05, 1, 10, 1000, 0):item(), -50, 1e-6)
  assert_near(numlua.ppmt(0.05, 1, 10, 1000, 0):item(),
    -79.5045749654566, 1e-6)
  assert_near(numlua.ipmt(0.05, 2, 10, 1000, 0):item(),
    -46.02477125172717, 1e-6)
end)

test("irr finds the internal rate of return", function()
  assert_near(numlua.irr({ -100, 60, 60 }):item(),
    0.13066238629180735, 1e-6)
end)

test("mirr computes modified IRR", function()
  assert_near(numlua.mirr({ -100, 50, 60 }, 0.1, 0.12):item(),
    -0.03836342729741005, 1e-6)
end)

test("rate recovers the periodic rate", function()
  assert_near(numlua.rate(10, -129.5045749654566, 1000, 0):item(),
    0.05, 1e-6)
end)

test("financial helpers validate periods and tables", function()
  assert_error(function() numlua.ipmt(0.05, 0, 10, 1000, 0) end, "1..nper")
  assert_near(numlua.ipmt({ 0.05 }, { 1 }, { 10 }, { 1000 }, { 0 }):get(1),
    -50, 1e-6)
end)
