--
-- Runnable numlua example.
--
-- From the repository root:
--   LUA_PATH="../luatorch/lua/?.lua;../luatorch/lua/?/init.lua;;" luajit examples/basic.lua
--
local script = arg and arg[0] or "examples/basic.lua"
local root = script:match("^(.*)[/\\]examples[/\\][^/\\]+$")
if root == nil or root == "" then
  root = "."
end
root = root:gsub("/+$", "")
if root == "" then
  root = "."
end
package.path = table.concat({
  root .. "/?.lua",
  root .. "/?/init.lua",
  root .. "/../luatorch/lua/?.lua",
  root .. "/../luatorch/lua/?/init.lua",
  root .. "/../../luatorch/lua/?.lua",
  root .. "/../../luatorch/lua/?/init.lua",
  root .. "/../luatorch/lua/?.lua",
  root .. "/../luatorch/lua/?/init.lua",
  package.path,
}, ";")

local torch = require("torch")
local numlua = require("numlua")
local unpack = table.unpack or unpack

local function heading(text)
  print("\n== " .. text .. " ==")
end

heading("Construction")
local a = numlua.arange(1, 7):reshape(2, 3)
assert(torch.is_tensor(a))
assert(numlua.dtype(a) == "int64")
print(a:format())
print("shape = " .. table.concat(numlua.shape(a), " x ") .. ", dtype = " ..
  numlua.dtype(a))

heading("Shape and reductions")
print("transpose:\n" .. numlua.transpose(a):format())
print("column sums:\n" .. numlua.sum(a, 1):format())
print("mean (integer input promotes to float64): " ..
  tostring(numlua.mean(a):item()) .. " (" .. numlua.dtype(numlua.mean(a)) .. ")")
print("population std: " .. tostring(numlua.std(a):item()) ..
  " (" .. numlua.dtype(numlua.std(a)) .. ")")
print("NaN-aware mean: " ..
  tostring(numlua.nanmean(numlua.array({ 1.0, 0 / 0, 3.0 })):item()))
print("flat argmax is 1-based: " .. tostring(numlua.argmax(a):item()))
print("per-row argmax:\n" .. numlua.argmax(a, 2):format())
print("stacked rows shape: " ..
  table.concat(numlua.shape(numlua.concatenate({ a, a }, 1)), " x "))

local split_rows = numlua.split(a, 2, 1)
local top, bottom = split_rows[1], split_rows[2]
print("split rows: " .. table.concat(numlua.shape(top), " x ") .. " and " ..
  table.concat(numlua.shape(bottom), " x "))
assert(top:equal(a:narrow(1, 1, 1)) and bottom:equal(a:narrow(1, 2, 1)))
local stacked = numlua.vstack({ numlua.array({ 1, 2 }),
  numlua.array({ 3, 4 }) })
print("vstack:\n" .. stacked:format())
print("block:\n" .. numlua.block({
  { numlua.array({ { 1 } }), numlua.array({ { 2 } }) },
  { numlua.array({ { 3 } }), numlua.array({ { 4 } }) },
}):format())
print("append: " .. table.concat(numlua.append(numlua.array({ 1, 2 }),
  { 3, 4 }):totable(), ", "))
print("rollaxis shape: " ..
  table.concat(numlua.shape(numlua.rollaxis(
    numlua.arange(24):reshape(2, 3, 4), 2, 1)), " x "))
print("rollaxis negative: " ..
  table.concat(numlua.shape(numlua.rollaxis(
    numlua.arange(24):reshape(2, 3, 4), 1, -1)), " x "))
print("moveaxis table shape: " .. table.concat(numlua.shape(
  numlua.moveaxis({ { 1, 2, 3 }, { 4, 5, 6 } }, 1, 2)), " x "))
print("flip table:\n" .. numlua.flip({ { 1, 2 }, { 3, 4 } }):format())
print("tile table: " .. table.concat(numlua.tile({ 1, 2 }, 2):totable(),
  ", "))
print("tril table:\n" .. numlua.tril({ { 1, 2 }, { 3, 4 } }):format())
print("sort table: " .. table.concat(numlua.sort({ 3, 1, 2 }):totable(),
  ", "))
print("ediff1d table: " .. table.concat(numlua.ediff1d({ 1, 4, 9 }):totable(),
  ", "))
print("sum table: " .. tostring(numlua.sum({ 1, 2, 3 }):item()))
print("var table: " .. tostring(numlua.var({ 1, 2, 3 }):item()))
print("nansum table: " .. tostring(numlua.nansum({ 1, 0 / 0, 3 }):item()))
print("nanvar table: " .. tostring(numlua.nanvar({ 1, 0 / 0, 3 }):item()))
print("nanmedian table: " .. tostring(numlua.nanmedian({ 1, 0 / 0, 3 }):item()))
print("median table: " .. tostring(numlua.median({ 1, 3, 2 })))
print("nonzero table: " .. table.concat(
  numlua.flatnonzero({ 0, 3, 0 }):totable(), ", "))
local counts = numlua.histogram({ 1, 2, 3 }, { bins = 2 })
print("histogram table counts: " .. table.concat(counts:totable(), ", "))
print("unique table: " .. table.concat(
  numlua.unique({ 3, 1, 3 }):totable(), ", "))
print("sqrt table: " .. table.concat(numlua.sqrt({ 1, 4, 9 }):totable(),
  ", "))
print("add table: " .. table.concat(numlua.add({ 1, 2 }, { 3, 4 }):totable(),
  ", "))
print("allclose tables: " .. tostring(numlua.allclose({ 1, 2 }, { 1, 2 })))
print("where tables: " .. table.concat(
  numlua.where({ 1, 0 }, { 10, 20 }, { 30, 40 }):totable(), ", "))
print("clip table: " .. table.concat(
  numlua.clip({ -1, 0, 2 }, 0, 1):totable(), ", "))
print("concatenate tables: " .. table.concat(
  numlua.concatenate({ { 1, 2 }, { 3 } }):totable(), ", "))
print("pad table: " .. table.concat(
  numlua.pad({ 1, 2 }, 1, "constant"):totable(), ", "))
local split_parts = numlua.split({ 1, 2, 3, 4 }, 2)
print("split tables: " .. table.concat(split_parts[2]:totable(), ", "))
print("trim_zeros table: " .. table.concat(
  numlua.trim_zeros({ 0, 1, 2, 0 }):totable(), ", "))
print("array2string table: " .. numlua.array2string({ 1, 2 }))
print("shape table: " .. table.concat(numlua.shape({ { 1, 2 } }), " x "))
print("packbits table: " .. numlua.packbits(
  { 1, 0, 1, 0, 0, 0, 0, 0 }):item())
print("fill_diagonal table:\n" .. numlua.fill_diagonal(
  { { 1, 2 }, { 3, 4 } }, 0):format())
print("sinc table: " .. table.concat(numlua.sinc({ 0, 1 }):totable(), ", "))
print("deg2rad table: " .. table.concat(
  numlua.deg2rad({ 0, 180 }):totable(), ", "))
print("dot tables: " .. numlua.dot({ 1, 2 }, { 3, 4 }):item())
print("det table: " .. numlua.linalg.det({ { 1, 2 }, { 3, 4 } }):item())
print("piecewise table: " .. table.concat(
  numlua.piecewise({ -1, 1 }, { { true, false } }, { 0, 1 }):totable(),
  ", "))
print("svdvals table: " .. table.concat(
  numlua.linalg.svdvals({ { 1, 0 }, { 0, 2 } }):totable(), ", "))
print("rank table: " .. numlua.linalg.matrix_rank(
  { { 1, 0 }, { 0, 1 } }):item())
print("vector_norm table: " .. numlua.linalg.vector_norm(
  { 3, 4 }):item())
print("eigvalsh table: " .. table.concat(
  numlua.linalg.eigvalsh({ { 2, 0 }, { 0, 1 } }):totable(), ", "))
local example_path = os.tmpname()
print("save table: " .. tostring(numlua.save(example_path, { 1, 2 })))
os.remove(example_path)
print("fromstring binary: " .. numlua.fromstring(
  "\0\0\128\63", "float32"):item())
print("ones_like table: " .. table.concat(
  numlua.ones_like({ 1, 2 }):totable(), ", "))
print("digitize table: " .. table.concat(
  numlua.digitize({ 0, 2, 6 }, { 1, 3, 5 }):totable(), ", "))
print("cross tables: " .. table.concat(
  numlua.cross({ 1, 0, 0 }, { 0, 1, 0 }):totable(), ", "))
print("fmod tables: " .. numlua.fmod({ 5.5 }, { 2 }):item())
print("around table: " .. table.concat(
  numlua.around({ 1.234, 5.678 }, 2):totable(), ", "))
print("amax table: " .. numlua.amax({ 1, 5, 3 }):item())
print("ndim/size table: " .. numlua.ndim({ { 1, 2 } }) .. "/" ..
  numlua.size({ { 1, 2 } }))
print("finfo float32 bits: " .. numlua.finfo("float32").bits)
print("cumulative_sum table: " .. table.concat(
  numlua.cumulative_sum({ 1, 2, 3 }):totable(), ", "))
print("permuted table: " .. table.concat(
  numlua.shape(numlua.permuted({ { 1, 2 } }, { 2, 1 })), " x "))
print("positive table: " .. table.concat(
  numlua.positive({ -1, 2 }):totable(), ", "))
print("asfarray dtype: " .. numlua.dtype(numlua.asfarray({ 1, 2 })))
print("kron table: " .. table.concat(
  numlua.kron({ 1, 2 }, { 3, 4 }):totable(), ", "))
print("floor_divide table: " .. table.concat(
  numlua.floor_divide({ 5, -5 }, { 2, 2 }):totable(), ", "))
print("fv table: " .. numlua.fv(0, 10, -100, -1000):item())
print("atleast_nd rank: " .. numlua.ndim(numlua.atleast_nd({ 1, 2 }, 3)))
print("irr table: " .. numlua.irr({ -100, 60, 60 }):item())
print("hanning center: " .. numlua.hanning(5):get(3))
print("triang center: " .. numlua.triang(5):get(3))
print("exponential center: " .. numlua.exponential(3):get(2))
print("gaussian center: " .. numlua.gaussian(5, 1):get(3))
print("require dtype: " .. numlua.dtype(
  numlua.require({ 1, 2 }, "float64")))
print("expand_dims shape: " .. table.concat(
  numlua.shape(numlua.expand_dims({ 1, 2 }, 1)), " x "))
print("unique unsorted: " .. table.concat(
  numlua.unique({ 3, 1, 3 }, { sorted = false }):totable(), ", "))
print("greater table: " .. tostring(numlua.greater({ 1, 3 }, 2):get(2)))
print("bitwise_and table: " .. numlua.bitwise_and({ 6 }, { 3 }):item())
print("gcd table: " .. numlua.gcd({ 12 }, { 18 }):item())
print("round decimals: " .. numlua.round({ 1.234 }, 2):get(1))
print("hazen quantile: " .. numlua.quantile(
  { 1, 2, 3, 4 }, 0.25, nil, nil, "hazen"))
print("fftfreq bin: " .. numlua.fft.fftfreq(4):get(2))
print("squeeze shape: " .. table.concat(
  numlua.shape(numlua.squeeze(numlua.zeros(1, 3, 1), { 1, 3 })), " x "))
local text_path = os.tmpname()
local text_handle = assert(io.open(text_path, "wb"))
text_handle:write("1 2\n")
text_handle:close()
print("genfromtxt usemask false: " ..
  numlua.genfromtxt(text_path, { usemask = false }):get(2))
os.remove(text_path)
print("as_strided view: " .. table.concat(
  numlua.lib.stride_tricks.as_strided({ 1, 2, 3, 4 }, { 2, 2 }, { 2, 1 })
    :reshape(-1):totable(), ","))
print("chebval: " .. numlua.polynomial.chebyshev.chebval(2,
  { 1, 2, 3 }):item())
print("chebint deriv: " .. table.concat(
  numlua.polynomial.chebyshev.chebder(
    numlua.polynomial.chebyshev.chebint({ 1, 2, 3 })):totable(), ","))
print("chebgrid2d corner: " .. numlua.polynomial.chebyshev.chebgrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(2, 2))
local gauss_nodes = numlua.polynomial.chebyshev.chebgauss(2)
print("chebgauss node: " .. gauss_nodes:get(1))
print("chebpts1(2) first: " .. numlua.polynomial.chebyshev.chebpts1(2):get(1))
print("cheb2poly const: " .. numlua.polynomial.chebyshev.cheb2poly(
  { 0, 1, 2, 3 }):get(1))
print("chebvander2d shape: " .. table.concat(
  numlua.shape(numlua.polynomial.chebyshev.chebvander2d(
    { 1, 2 }, { 3, 4 }, { 1, 1 })), " x "))
print("chebvalnd value: " .. numlua.polynomial.chebyshev.chebvalnd(
  { 1, 1 }, { { 1, 2 }, { 3, 4 } }):item())
print("legval: " .. numlua.polynomial.legendre.legval(
  2, { 1, 2, 3 }):item())
print("legder: " .. numlua.polynomial.legendre.legder(
  { 1, 2, 3 }):get(2))
local leg_nodes, leg_weights = numlua.polynomial.legendre.leggauss(2)
print("leggauss weight: " .. leg_weights:get(1))
print("legval2d: " .. numlua.polynomial.legendre.legval2d(
  1, 1, { { 1, 2 }, { 3, 4 } }):item())
print("leggrid2d: " .. numlua.polynomial.legendre.leggrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(2, 2))
print("legpow: " .. table.concat(
  numlua.polynomial.legendre.legpow({ 0, 1 }, 2):totable(), ","))
print("hermval: " .. numlua.polynomial.hermite.hermval(
  2, { 1, 2, 3 }):item())
print("hermder: " .. numlua.polynomial.hermite.hermder(
  { 1, 2, 3 }):get(2))
print("poly2herm: " .. table.concat(
  numlua.polynomial.hermite.poly2herm({ 1, 2, 3 }):totable(), ","))
print("hermval2d: " .. numlua.polynomial.hermite.hermval2d(
  1, 1, { { 1, 2 }, { 3, 4 } }):item())
print("hermgrid2d: " .. numlua.polynomial.hermite.hermgrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(2, 2))
local herm_nodes, herm_weights = numlua.polynomial.hermite.hermgauss(3)
print("hermgauss weight: " .. herm_weights:get(2))
print("lagval: " .. numlua.polynomial.laguerre.lagval(
  2, { 1, 2, 3 }):item())
print("lagder: " .. numlua.polynomial.laguerre.lagder(
  { 1, 2, 3 }):get(1))
print("poly2lag: " .. table.concat(
  numlua.polynomial.laguerre.poly2lag({ 1, 2, 3 }):totable(), ","))
print("lagval2d: " .. numlua.polynomial.laguerre.lagval2d(
  0, 0, { { 1, 2 }, { 3, 4 } }):item())
print("laggrid2d: " .. numlua.polynomial.laguerre.laggrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(1, 1))
local lag_nodes, lag_weights = numlua.polynomial.laguerre.laggauss(2)
print("laggauss weight: " .. lag_weights:get(1))
print("hermeval: " .. numlua.polynomial.hermite_e.hermeval(
  2, { 1, 2, 3 }):item())
print("hermeder: " .. numlua.polynomial.hermite_e.hermeder(
  { 1, 2, 3 }):get(2))
print("poly2herme: " .. table.concat(
  numlua.polynomial.hermite_e.poly2herme({ 1, 2, 3 }):totable(), ","))
print("hermeval2d: " .. numlua.polynomial.hermite_e.hermeval2d(
  1, 1, { { 1, 2 }, { 3, 4 } }):item())
print("hermegrid2d: " .. numlua.polynomial.hermite_e.hermegrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(2, 2))
local he_nodes, he_weights = numlua.polynomial.hermite_e.hermegauss(2)
print("hermegauss weight: " .. he_weights:get(1))
print("poly.polyval: " .. numlua.polynomial.polynomial.polyval(
  2, { 1, 2, 3 }):item())
print("poly.polyder: " .. numlua.polynomial.polynomial.polyder(
  { 1, 2, 3 }):get(2))
print("poly.polyroots: " .. numlua.polynomial.polynomial.polyroots(
  { -1, 0, 1 }):get(2))
print("poly.polyval2d: " .. numlua.polynomial.polynomial.polyval2d(
  1, 1, { { 1, 2 }, { 3, 4 } }):item())
print("poly.polygrid2d: " .. numlua.polynomial.polynomial.polygrid2d(
  { 0, 1 }, { 0, 1 }, { { 1, 2 }, { 3, 4 } }):get(2, 2))
print("slice alias: " .. numlua.size(numlua.delete(
  { 1, 2, 3, 4 }, numlua.s_(2, 3))))
local minv, maxv = numlua.minmax({ 3, 1, 4, 2 })
print("minmax: " .. minv:item() .. "," .. maxv:item())
local topv, topi = numlua.top_k({ 3, 1, 4, 2 }, 1)
print("top_k: " .. topv:item() .. "," .. topi:item())
print("pow alias: " .. numlua.pow({ 2 }, 3):item())
print("is_busday: " .. tostring(numlua.is_busday("2020-01-06"):item()))
print("sort_complex: " .. numlua.sort_complex({ 5, 3, 1 }):real():get(1))
local byte_lo, byte_hi = numlua.lib.array_utils.byte_bounds(
  numlua.array({ 1, 2, 3 }, { dtype = "float64" }))
print("byte_bounds: " .. (byte_hi - byte_lo))
print("format magic: " .. #numlua.lib.format.magic(1, 0))
print("format descr: " .. numlua.lib.format.dtype_to_descr("float64"))
print("random state: " .. numlua.random.get_state().algorithm)
print("NumpyVersion: " .. numlua.lib.NumpyVersion("1.2.3").version)
print("poly1d: " .. numlua.poly1d({ 1, 2, 3 })(2):item())
print("poly1d reverse: " .. (2 + numlua.poly1d({ 1, 2, 3 }))[0])
print("poly1d sum: " .. numlua.sum(numlua.poly1d({ 1, 2, 3 })):item())
print("poly1d ufunc: " .. numlua.add(numlua.poly1d({ 1, 2, 3 }), 1):get(1))
print("fromstring like: " .. numlua.fromstring("4,5", "int32", -1, ",",
  { like = {} }):get(2))
print("append promote: " .. numlua.append(
  numlua.array({ 1 }, { dtype = "int32" }),
  numlua.array({ 2 }, { dtype = "float32" })):dtype())
print("dot promote: " .. numlua.dot(
  numlua.array({ 1, 2 }, { dtype = "int32" }),
  numlua.array({ 3, 4 }, { dtype = "float32" })):dtype())
print("einsum promote: " .. numlua.einsum(
  "i,i->",
  numlua.array({ 1, 2 }, { dtype = "int32" }),
  numlua.array({ 3, 4 }, { dtype = "float32" })):dtype())
print("trapezoid dtype: " .. numlua.trapezoid(
  numlua.array({ 1, 2, 3 }, { dtype = "int64" })):dtype())
print("linalg det dtype: " .. numlua.linalg.det(
  numlua.array({ { 2, 0 }, { 0, 3 } }, { dtype = "int64" })):dtype())
print("memmap alias: " .. type(numlua.memmap))
local flat = numlua.flatiter(numlua.array({ 7, 8 }))
print("flatiter first: " .. flat())
local spectrum = numlua.fft.fft(
  numlua.array({ 1, 0, 0, 0 }, { dtype = "float64" }))
print("fft DC: " .. spectrum:real():get(1))
local eigenvalues = numlua.linalg.eigvals(
  numlua.array({ { 0, -1 }, { 1, 0 } }, { dtype = "float64" }))
print("eig imag: " .. eigenvalues:imag():get(1))
print("complex angle: " .. string.format("%.0f",
  numlua.angle(numlua.fft.fft(
    numlua.array({ 1, 0, 0, 0 }, { dtype = "float64" }))):get(1)))
print("complex sign abs: " .. numlua.abs(numlua.sign(spectrum)):get(1))
print("complex round: " .. numlua.round(spectrum):real():get(1))
local scimath_sqrt = numlua.lib.scimath.sqrt(-4)
print("scimath imag: " .. scimath_sqrt:imag():item())
print("complex median real: " .. numlua.median(spectrum):real():item())
print("polyutils trim: " .. numlua.polynomial.polyutils.trimcoef(
  { 1, 2, 0 }):numel())
print("sqrtm: " .. numlua.linalg.sqrtm(
  numlua.array({ { 4, 0 }, { 0, 9 } }, { dtype = "float64" })):get(1, 1))
print("complex quantile: " .. numlua.quantile(spectrum, 0.5):real():item())
print("complex unique: " .. numlua.unique(spectrum):numel())
print("complex sort: " .. numlua.sort_complex(spectrum):dtype())
print("complex bincount: " .. numlua.bincount(
  { 1, 1 }, numlua.fft.fft(numlua.array({ 1, 2 },
    { dtype = "float64" }))):real():get(2))
print("chebval complex: " .. numlua.polynomial.chebyshev.chebval(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" })),
  { 1, 2 }):real():get(1))
print("complex roots: " .. numlua.roots({ 1, 0, 1 }):dtype())
print("complex chebadd: " .. numlua.polynomial.chebyshev.chebadd(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" })),
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" }))):dtype())
print("complex chebder: " .. numlua.polynomial.chebyshev.chebder(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" }))):dtype())
print("complex chebmul: " .. numlua.polynomial.chebyshev.chebmul(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" })),
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" }))):dtype())
local leg_demo = numlua.polynomial.legendre.legfromroots(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" })))
print("complex legroots: " ..
  numlua.polynomial.legendre.legroots(leg_demo):dtype())
local comp_demo = numlua.polynomial.legendre.legcompanion(
  numlua.fft.fft(numlua.array({ 1, 2 }, { dtype = "float64" })))
print("complex legcompanion: " .. numlua.size(comp_demo, 1) .. "x" ..
  numlua.size(comp_demo, 2) .. " " .. comp_demo:dtype())
print("complex max: " .. numlua.max(spectrum):real():item())
print("complex polyfromroots: " ..
  numlua.polynomial.polynomial.polyfromroots(spectrum):dtype())
local cstart = numlua.array({ 1 }, { dtype = "complex128" })
local cstop = numlua.array({ 2 }, { dtype = "complex128" })
print("complex linspace: " ..
  numlua.linspace(cstart, cstop, 2):dtype())
print("complex arange: " .. numlua.arange(cstart, cstop,
  numlua.array({ 1 }, { dtype = "complex128" })):dtype())
print("complex sinc: " .. numlua.sinc(spectrum):dtype())
local poly_demo = numlua.polynomial.Polynomial({ 1, 2, 3 })
print("Polynomial class: " .. poly_demo(2):item())
print("Polynomial convert: " .. poly_demo:convert(nil, nil,
  numlua.polynomial.Chebyshev)(2):item())
local poly_fit = numlua.polynomial.Polynomial.fit(
  numlua.array({ 0, 1, 2 }, { dtype = "float64" }),
  numlua.array({ 1, 3, 5 }, { dtype = "float64" }), 1)
print("Polynomial fit domain: " .. poly_fit.domain:get(2))
print("Polynomial identity: " .. numlua.polynomial.Polynomial.identity(
  { 0, 2 }, { -1, 1 })(2):item())
print("AxisError: " .. tostring(numlua.exceptions.AxisError(2, 1)))
print("cross 2D: " .. numlua.cross({ 1, 2 }, { 3, 4 }):item())
print("complex tan: " .. numlua.tan(spectrum):dtype())
print("complex exp2: " .. numlua.exp2(spectrum):dtype())
print("complex fromstring: " .. numlua.fromstring("(1+2j),3-4j",
  "complex128", nil, ","):dtype())
local ok_fabs = pcall(numlua.fabs, spectrum)
print("complex fabs rejected: " .. tostring(not ok_fabs))
local herm = numlua.array({ { 2, 0 }, { 0, 3 } }, { dtype = "float64" })
local herm_values = numlua.linalg.eigvalsh(herm)
print("eigvalsh values: " .. herm_values:dtype())
print("einsum trace: " .. numlua.einsum("ii->", herm):item())
print("einsum implicit: " .. numlua.einsum("ii", herm):item())
print("asmatrix shape: " .. table.concat(numlua.asmatrix({ 1, 2 }):sizes(), "x"))
print("PINF: " .. tostring(numlua.PINF))
local wrapped = numlua.deprecate("example")(function(x) return x + 1 end)
print("deprecate: " .. tostring(wrapped(1)))
local caught = numlua.warnings.catch_warnings(function()
  numlua.warnings.warn("example warning")
end, { record = true })
print("warnings captured: " .. tostring(#caught))
print("unwrap int: " .. tostring(numlua.unwrap(
  numlua.array({ 0, 1, 2, -1, 0 }, { dtype = "int32" }), nil, nil, 4):dtype()))
local permed = numlua.random.default_rng(7):permuted(
  numlua.array({ 1, 2, 3, 4 }, { dtype = "int64" }))
print("permuted sum: " .. tostring(permed:sum():item()))
print("tobytes complex: " .. tostring(#numlua.tobytes(spectrum):sub(1, 1)))
print("seed seq: " .. tostring(numlua.random.SeedSequence(1):generate_state(2):dtype()))
print("complex eigvals: " .. tostring(numlua.linalg.eigvals(
  numlua.array({ { 2, 0 }, { 0, 3 } }, { dtype = "complex128" })):dtype()))
print("format parser: " .. numlua.format_parser("i4,f8", "a,b").titles[2])
print("lookfor complex: " .. tostring(#numlua.lookfor("complex")))
print("memusage: " .. tostring(numlua.testing.memusage() > 0))
print("testing equal: " .. tostring(numlua.testing.assert_equal(
  { 1, 2 }, { 1, 2 })))
print("testing approx: " .. tostring(numlua.testing.assert_approx_equal(
  1, 1.00000001)))
local iterator = numlua.lib.Arrayterator({ 1, 2, 3 }, 2)
local first_block = iterator:blocks()()
print("Arrayterator block: " .. first_block:numel())
print("version metadata: " .. numlua.__version__)
local rng = numlua.random.default_rng(42)
print("default_rng: " .. rng:random({ 1 }):get(1))
print("default_rng gamma: " .. rng:gamma(2, 1, { 1 }):get(1))
local data_source = numlua.lib.npyio.DataSource("examples")
print("DataSource path: " .. data_source:abspath("basic.lua"))
print("trim_zeros 2D: " .. numlua.trim_zeros(
  { { 0, 0, 0 }, { 0, 5, 0 }, { 0, 0, 0 } }):numel())
print("var axis table: " .. numlua.var(
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  { 1, 2 }):item())
print("sum axis table: " .. numlua.sum(
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  { 1, 2 }):item())
print("median axis table: " .. numlua.median(
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  { 1, 2 }):item())
print("count_nonzero axes: " .. numlua.count_nonzero(
  { { 1, 0 }, { 0, 2 } }, { 1, 2 }):item())
print("quantile axes: " .. numlua.quantile(
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  0.5, { 1, 2 }):item())
print("average keepdims: " .. numlua.average(
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  1, nil, false, true):get(1, 1))
local shuffling = numlua.arange(6, { dtype = "int64" }):reshape({ 2, 3 })
numlua.random.shuffle(shuffling, 2)
print("shuffle axis: " .. shuffling:size(2))
local fit_c, fit_res, fit_rank = numlua.polynomial.chebyshev.chebfit(
  { 0, 1, -1 }, { 1, 3, 3 }, 1, { full = true })
print("chebfit rank: " .. fit_rank:item())
print("fmax table: " .. numlua.fmax({ 0 / 0, 2 }, { 5, 1 }):get(1))
print("roll multi:\n" .. numlua.roll(numlua.array({
  { 1, 2, 3 }, { 4, 5, 6 },
}), { 1, 1 }, { 1, 2 }):format())
print("flip all:\n" .. numlua.flip(numlua.array({
  { 1, 2 }, { 3, 4 },
})):format())

print("diag:\n" .. numlua.diag(numlua.array({ 1, 2, 3 })):format())
print("tril:\n" .. numlua.tril(numlua.array({
  { 1, 2 },
  { 3, 4 },
})):format())
assert(numlua.diag(numlua.array({ 1, 1 })):equal(numlua.eye(2)))

print("rot90:\n" .. numlua.rot90(a):format())
print("diagonal: " .. table.concat(numlua.diagonal(a):totable(), ", "))
print("trace = " .. tostring(numlua.trace(a):item()))
assert(numlua.trace(a):item() == 6)
local like = numlua.zeros_like(a, { dtype = "float64" })
assert(numlua.dtype(like) == "float64" and like:sum():item() == 0)
local blank = numlua.empty(2, 3, { dtype = "int32" })
print("empty shape: " .. table.concat(numlua.shape(blank), " x "))
local promoted = numlua.array({ 1, 2 }, { ndmin = 2, order = "C" })
print("ndmin/order shape: " .. table.concat(numlua.shape(promoted), " x "))
assert(numlua.asarray(promoted, { copy = false }) == promoted)

local grid_x, grid_y = unpack(numlua.meshgrid(
  numlua.array({ 1, 2 }), numlua.array({ 10, 20 }), { indexing = "ij" }))
print("meshgrid ij shapes: " .. table.concat(numlua.shape(grid_x), " x ") ..
  " and " .. table.concat(numlua.shape(grid_y), " x "))
assert(grid_x:get(2, 1) == 2 and grid_y:get(2, 1) == 10)

local gradient = numlua.gradient(numlua.array({ 1, 4, 9, 16 },
  { dtype = "float64" }))
print("gradient: " .. table.concat(gradient:totable(), ", "))
assert(gradient:get(1) == 3 and gradient:get(4) == 7)
local edge2 = numlua.gradient(numlua.array({ 0, 1, 4, 9 },
  { dtype = "float64" }), nil, nil, { edge_order = 2 })
print("gradient edge_order=2: " .. table.concat(edge2:totable(), ", "))
assert(edge2:get(1) == 0 and edge2:get(4) == 6)

print("product reduction: " .. tostring(numlua.prod(a):item()))
print("peak-to-peak: " .. tostring(numlua.ptp(a):item()))
assert(numlua.prod(a):item() == 720 and numlua.ptp(a):item() == 5)
print("average: " .. tostring(numlua.average(a):item()))
print("weighted average: " .. tostring(numlua.average(
  numlua.array({ 1, 2, 3 }), nil, { 1, 2, 3 }):item()))
local nan_values = numlua.array({ 1, 0 / 0, -2, 3 })
print("nanargmin/nanargmax: " ..
  tostring(numlua.nanargmin(nan_values):item()) .. "/" ..
  tostring(numlua.nanargmax(nan_values):item()))
print("nanmedian: " .. tostring(numlua.nanmedian(nan_values):item()))
print("nanquantile: " .. tostring(numlua.nanquantile(nan_values, 0.5):item()))
print("nanquantile lower: " .. tostring(numlua.nanquantile(
  nan_values, 0.5, nil, false, "lower"):item()))
print("iqr: " .. tostring(numlua.iqr(numlua.array({ 1, 2, 3, 4 })):item()))
print("quantile lower: " .. tostring(numlua.quantile(
  numlua.array({ 1, 2, 3, 4 }), 0.5, nil, false, "lower")))
print("broadcast_shapes: " ..
  table.concat(numlua.broadcast_shapes({ 2, 1, 3 }, { 1, 4, 1 }), " x "))
print("diff with edges: " .. table.concat(numlua.diff(
  numlua.array({ 1, 2, 3 }), 1, 1, 0, 10):totable(), ", "))
print("ediff1d: " ..
  table.concat(numlua.ediff1d(numlua.array({ { 1, 2 }, { 4, 7 } }),
    99, 0):totable(), ", "))
assert(numlua.nanargmin(nan_values):item() == 3)
assert(numlua.nanargmax(nan_values):item() == 4)
print("covariance:\n" .. numlua.cov(numlua.array({
  { 1, 2, 3 }, { 2, 4, 6 },
})):format())
print("correlation:\n" .. numlua.corrcoef(numlua.array({
  { 1, 2, 3 }, { 2, 4, 6 },
})):format())
local fit = numlua.polyfit(numlua.array({ 0, 1, 2, 3 }),
  numlua.array({ 3, 5, 7, 9 }), 1)
print("polyfit: " .. table.concat(fit:totable(), ", "))
local weighted = numlua.polyfit(numlua.array({ 0, 1, 2 }),
  numlua.array({ 1, 3, 100 }), 1, nil, nil, { 1, 1, 0 })
print("polyfit weights: " .. table.concat(weighted:totable(), ", "))
local _, _, rank, singular, rcond = numlua.polyfit(
  numlua.array({ 0, 1, 2, 3 }), numlua.array({ 0, 1, 4, 9 }), 2, nil, true)
print("polyfit full: " .. tostring(rank:item()) .. "/" ..
  tostring(singular:numel()) .. "/" .. tostring(rcond))
local _, coefficient_covariance = numlua.polyfit(
  numlua.array({ 0, 1, 2, 3 }), numlua.array({ 1, 3, 5, 7 }), 1,
  nil, false, nil, true)
print("polyfit cov: " .. tostring(coefficient_covariance:numel()))
print("cov fweights: " .. tostring(numlua.cov(
  numlua.array({ 1, 2, 3 }), nil, true, 0, { 1, 1, 2 }):item()))
print("polyval at 2: " .. tostring(numlua.polyval(numlua.poly1d(fit), 2):item()))
print("polyadd: " .. table.concat(numlua.polyadd({ 1, 2 }, { 1 }):totable(),
  ", "))
print("polymul: " .. table.concat(numlua.polymul({ 1, 1 }, { 1, -1 })
  :totable(), ", "))
print("polyder: " .. table.concat(numlua.polyder({ 1, 2, 3 }):totable(), ", "))
print("poly roots: " .. table.concat(numlua.poly({ 1, 2 }):totable(), ", "))
local counts, edges = numlua.histogram(numlua.array({ 0, 1, 2, 3, 4 }),
  { bins = 2 })
print("histogram counts: " .. table.concat(counts:totable(), ", ") ..
  " edges: " .. table.concat(edges:totable(), ", "))
print("histogram auto edges: " .. table.concat(
  numlua.histogram_bin_edges(numlua.array({ 0, 1, 2, 3, 4 }),
    { bins = "auto" }):totable(), ", "))
print("histogram sturges edges: " .. table.concat(
  numlua.histogram_bin_edges(numlua.array({ 0, 1, 2, 3, 4 }),
    { bins = "sturges" }):totable(), ", "))
local histogram2d = numlua.histogram2d(numlua.array({ 0.5, 1.5 }),
  numlua.array({ 0.5, 1.5 }), { bins = 2, range = { { 0, 2 }, { 0, 2 } } })
print("histogram2d:\n" .. histogram2d:format())
print("histogramdd:\n" .. numlua.histogramdd(numlua.array({
  { 0.5, 0.5 }, { 1.5, 1.5 },
}), { bins = 2, range = { { 0, 2 }, { 0, 2 } } }):format())
print("histogram2d string bins:\n" .. numlua.histogram2d(
  numlua.arange(1, 6), numlua.arange(1, 6),
  { bins = { "sturges", "sqrt" } }):format())
print("histogramdd string bins:\n" .. numlua.histogramdd(numlua.array({
  { 1, 2 }, { 2, 3 }, { 3, 4 }, { 4, 5 },
}), { bins = { "auto", "sqrt" } }):format())
local gx, gy = numlua.mgrid({ 0, 2 }, { 0, 2 })
print("mgrid shape: " .. table.concat(numlua.shape(gx), " x ") .. "/" ..
  table.concat(numlua.shape(gy), " x "))
local ndindex = numlua.ndindex({ 2, 2 })
local first_coordinates = ndindex()
print("ndindex first: " .. table.concat(first_coordinates, ", "))
local ndenumerate = numlua.ndenumerate(numlua.array({ { 10, 20 } }))
local first_index, first_value = ndenumerate()
print("ndenumerate first: " .. table.concat(first_index, ", ") .. "=" ..
  tostring(first_value))
local counter = 0
print("fromiter: " .. table.concat(numlua.fromiter(function()
  counter = counter + 1
  if counter <= 3 then return counter end
end, "int64"):totable(), ", "))
print("packbits: " .. table.concat(numlua.packbits(
  numlua.array({ 1, 0, 1, 0, 0, 0, 0, 1 })):totable(), ", "))
print("packbits axis: " .. table.concat(numlua.packbits(numlua.array({
  { 1, 0, 1, 0, 0, 0, 0, 1 },
  { 0, 1, 0, 0, 1, 1, 0, 1 },
}, { dtype = "uint8" }), "big", 2):reshape(-1):totable(), ", "))
local ints = numlua.array({ 6, 5 }, { dtype = "int32" })
print("bitwise and/or/xor: " ..
  table.concat(numlua.bitwise_and(ints, 3):totable(), ", ") .. "/" ..
  table.concat(numlua.bitwise_or(ints, 3):totable(), ", ") .. "/" ..
  table.concat(numlua.bitwise_xor(ints, 3):totable(), ", "))
print("invert/shift: " .. table.concat(numlua.invert(ints):totable(), ", ") ..
  "/" .. table.concat(numlua.left_shift(ints, 1):totable(), ", "))
print("bitwise aliases: " ..
  table.concat(numlua.bitwise_invert(ints):totable(), ", ") .. "/" ..
  table.concat(numlua.bitwise_left_shift(ints, 1):totable(), ", "))
print("bitwise_count: " ..
  table.concat(numlua.bitwise_count(ints):totable(), ", "))
print("isdtype: " .. tostring(numlua.isdtype("int32", "signed integer")))
print("binary_repr: " .. numlua.binary_repr(-5, 8))
print("array2string: " .. numlua.array2string(numlua.array({ 1, 2, 3 })))
print("array_repr: " .. numlua.array_repr(numlua.array({ 1, 2, 3 })))
print("array_repr dtype: " .. numlua.array_repr(numlua.array({ 1, 2 },
  { dtype = "int64" }), { dtype = true }))
numlua.set_printoptions({ precision = 3, separator = ", " })
print("printoptions: " .. numlua.array2string(numlua.array({ 1.2345 })))
print("print threshold: " .. numlua.printoptions({
  threshold = 5, edgeitems = 2,
}, function() return numlua.array2string(numlua.arange(1, 11)) end))
print("print wrap: " .. numlua.printoptions({
  max_line_width = 4,
}, function() return numlua.array2string(numlua.array({ 1, 2, 3 })) end))
print("print 2d summary: " .. numlua.array2string(numlua.arange(1, 17):reshape(4, 4),
  { threshold = 5, edgeitems = 1 }))
print("print 3d summary: " .. numlua.array2string(numlua.arange(1, 17):reshape(2, 2, 4),
  { threshold = 5, edgeitems = 1 }))
print("print nested wrap: " .. numlua.array2string(numlua.array({
  { 1, 2, 3 }, { 4, 5, 6 },
}), { max_line_width = 3 }))
print("format positional: " .. numlua.format_float_positional(1.23,
  { precision = 3, trim = "-" }))
print("format scientific: " .. numlua.format_float_scientific(1.2,
  { precision = 2, trim = "0" }))
print("format unique/padded: " .. numlua.format_float_positional(1 / 3,
  { unique = true, pad_left = 1, pad_right = 1 }))
print("formatter: " .. numlua.array2string(numlua.array({ 1.234, 5.678 }),
  { formatter = function(value) return string.format("%.1f", value) end }))
print("nan/inf strings: " .. numlua.array2string(numlua.array({ 0 / 0,
  math.huge }), { nanstr = "NaN", infstr = "Inf" }))
print("floatmode unique: " .. numlua.array2string(numlua.array({ 1 / 3 }),
  { floatmode = "unique" }))
numlua.set_printoptions(nil)
print("base_repr: " .. numlua.base_repr(255, 16))
local double = numlua.vectorize(function(value) return value * 2 end)
print("vectorize: " .. table.concat(double(
  numlua.array({ 1, 2, 3 })):totable(), ", "))
print("vectorize excluded: " .. table.concat(numlua.vectorize(
  function(value, offset) return value + offset end, nil, { 2 })(
  numlua.array({ 1, 2, 3 }), 10):totable(), ", "))
local pair = numlua.frompyfunc(function(a, b) return a + b, a * b end, 2, 2)
local pair_sum, pair_product = pair(numlua.array({ 1, 2 }),
  numlua.array({ 3, 4 }))
print("frompyfunc: " .. table.concat(pair_sum:totable(), ", ") .. " / " ..
  table.concat(pair_product:totable(), ", "))
print("fromfunction: " .. numlua.fromfunction(function(coordinates)
  return coordinates[1]:mul(10):add(coordinates[2])
end, { 2, 3 }):format())
print("lexsort: " .. table.concat(numlua.lexsort({
  numlua.array({ 1, 1, 0 }), numlua.array({ 0, 1, 0 }),
}):totable(), ", "))
print("lexsort N-D:\n" .. numlua.lexsort({
  numlua.zeros(2, 3), numlua.array({ { 3, 2, 1 }, { 6, 5, 4 } }),
}):format())
numlua.random.seed(42)
print("random rand: " ..
  table.concat(numlua.random.rand(2, 2):reshape(-1):totable(), ", "))
print("random randint: " ..
  table.concat(numlua.random.randint(1, 5, { 4 }):totable(), ", "))
print("random uniform: " ..
  table.concat(numlua.random.uniform(-1, 1, { 2 }):totable(), ", "))
print("random randn: " ..
  table.concat(numlua.random.randn(2):totable(), ", "))
print("random normal: " ..
  table.concat(numlua.random.normal(10, 1, { 2 }):totable(), ", "))
print("random binomial: " ..
  table.concat(numlua.random.binomial(5, 0.5, { 2 }):totable(), ", "))
print("random choice: " ..
  table.concat(numlua.random.choice({ 10, 20, 30 }, 3):totable(), ", "))
local shuffled = numlua.array({ 1, 2, 3 })
numlua.random.shuffle(shuffled)
print("random shuffle: " .. table.concat(shuffled:totable(), ", "))
print("random permutation: " ..
  table.concat(numlua.random.permutation(4):totable(), ", "))
print("random standard_normal: " ..
  table.concat(numlua.random.standard_normal({ 2 }):totable(), ", "))
print("random exponential: " ..
  table.concat(numlua.random.exponential(1, { 2 }):totable(), ", "))
print("random poisson: " ..
  table.concat(numlua.random.poisson(3, { 2 }):totable(), ", "))
print("random geometric: " ..
  table.concat(numlua.random.geometric(0.5, { 2 }):totable(), ", "))
print("random gamma: " ..
  table.concat(numlua.random.gamma(2, 1, { 2 }):totable(), ", "))
print("random beta: " ..
  table.concat(numlua.random.beta(2, 5, { 2 }):totable(), ", "))
print("random chisquare: " ..
  table.concat(numlua.random.chisquare(3, { 2 }):totable(), ", "))
print("random standard_exponential: " ..
  table.concat(numlua.random.standard_exponential({ 2 }):totable(), ", "))
print("random logistic: " ..
  table.concat(numlua.random.logistic(0, 1, { 2 }):totable(), ", "))
print("random laplace: " ..
  table.concat(numlua.random.laplace(0, 1, { 2 }):totable(), ", "))
print("random rayleigh: " ..
  table.concat(numlua.random.rayleigh(1, { 2 }):totable(), ", "))
print("random dirichlet: " ..
  numlua.random.dirichlet({ 1, 2, 3 }):format())
print("random multinomial: " ..
  table.concat(numlua.random.multinomial(5, { 0.2, 0.8 }):totable(), ", "))
print("random pareto: " ..
  table.concat(numlua.random.pareto(2, { 2 }):totable(), ", "))
print("random weibull: " ..
  table.concat(numlua.random.weibull(2, { 2 }):totable(), ", "))
print("random lognormal: " ..
  table.concat(numlua.random.lognormal(0, 0.5, { 2 }):totable(), ", "))
print("random gumbel: " ..
  table.concat(numlua.random.gumbel(0, 1, { 2 }):totable(), ", "))
print("random standard_cauchy: " ..
  table.concat(numlua.random.standard_cauchy({ 2 }):totable(), ", "))
print("random standard_t: " ..
  table.concat(numlua.random.standard_t(5, { 2 }):totable(), ", "))
print("random f: " .. table.concat(numlua.random.f(4, 7, { 2 }):totable(),
  ", "))
print("random negative_binomial: " ..
  table.concat(numlua.random.negative_binomial(2, 0.5, { 2 }):totable(),
    ", "))
print("random logseries: " ..
  table.concat(numlua.random.logseries(0.5, { 2 }):totable(), ", "))
print("random multivariate_normal: " ..
  numlua.random.multivariate_normal({ 0, 1 }, { { 1, 0 }, { 0, 1 } },
    { 2 }):format())
print("random triangular: " ..
  table.concat(numlua.random.triangular(0, 0.5, 1, { 2 }):totable(), ", "))
print("random hypergeometric: " ..
  table.concat(numlua.random.hypergeometric(5, 5, 4, { 2 }):totable(), ", "))
print("random zipf: " ..
  table.concat(numlua.random.zipf(2, { 2 }):totable(), ", "))
print("random wald: " ..
  table.concat(numlua.random.wald(1, 2, { 2 }):totable(), ", "))
print("random vonmises: " ..
  table.concat(numlua.random.vonmises(0, 2, { 2 }):totable(), ", "))
print("random power: " ..
  table.concat(numlua.random.power(2, { 2 }):totable(), ", "))
print("random noncentral_chisquare: " ..
  table.concat(numlua.random.noncentral_chisquare(3, 2, { 2 }):totable(),
    ", "))
print("random noncentral_f: " ..
  table.concat(numlua.random.noncentral_f(4, 7, 2, { 2 }):totable(), ", "))
print("random_integers: " ..
  table.concat(numlua.random.random_integers(1, 3, { 4 }):totable(), ", "))
print("random tomaxint: " ..
  table.concat(numlua.random.tomaxint({ 2 }):totable(), ", "))
print("random aliases: " .. table.concat(numlua.random.random({ 2 }):totable(),
  ", ") .. "/" .. table.concat(numlua.random.ranf({ 2 }):totable(), ", "))
print("random bytes length: " .. #numlua.random.bytes(4))
print("random multivariate_hypergeometric:\n" ..
  numlua.random.multivariate_hypergeometric({ 5, 3, 2 }, 4, { 2 }):format())
print("ravel: " .. table.concat(numlua.ravel_multi_index(
  { { 1, 2 }, { 2, 3 } }, { 2, 3 }):totable(), ", "))
print("ravel wrap: " .. table.concat(numlua.ravel_multi_index(
  { { 3, 4 }, { 2, 3 } }, { 2, 3 }, "C", "wrap"):totable(), ", "))
local row, column = numlua.unravel_index(
  numlua.array({ 2, 6 }, { dtype = "int64" }), { 2, 3 })
print("unravel: " .. table.concat(row:totable(), ", ") .. " / " ..
  table.concat(column:totable(), ", "))
print("logspace: " .. table.concat(numlua.logspace(0, 2, 3):totable(), ", "))
print("geomspace: " ..
  table.concat(numlua.geomspace(1, 1000, 4):totable(), ", "))
print("tri:\n" .. numlua.tri(3):format())
print("pad empty shape: " .. table.concat(numlua.shape(
  numlua.pad(numlua.zeros(2, 3), 1, "empty")), " x "))
print("pad reflect odd: " .. table.concat(numlua.pad(
  numlua.array({ 1, 2, 3 }), 2, "reflect", nil, "odd"):totable(), ", "))
print("pad mode table:\n" .. numlua.pad(numlua.array({
  { 1, 2 }, { 3, 4 },
}), 1, { "edge", "wrap" }):format())
print("pad callable: " .. table.concat(numlua.pad(
  numlua.array({ 1, 2, 3 }), 1, function(vector, before, after)
    local output = {}
    for _ = 1, before + vector:numel() + after do output[#output + 1] = 7 end
    return output
  end):totable(), ", "))
print("Vandermonde:\n" .. numlua.vander(numlua.array({ 1, 2, 3 })):format())
assert(numlua.identity(2):equal(numlua.eye(2)))
print("eye rectangular:\n" .. numlua.eye(2, 3, { k = 1 }):format())
local spaced, step = numlua.linspace(0, 1, 4, {
  endpoint = false, retstep = true,
})
print("linspace endpoint/retstep: " ..
  table.concat(spaced:totable(), ", ") .. " step=" .. tostring(step))
local compressed = numlua.compress({ true, false, true }, a, 2)
print("compress columns:\n" .. compressed:format())
assert(compressed:size(2) == 2 and compressed:get(1, 2) == 3)

print("trapezoid: " .. tostring(numlua.trapezoid(
  numlua.array({ 1, 2, 3 })):item()))
local dot_product = numlua.dot(a,
  numlua.array({ 1, 1, 1 }, { dtype = "int64" }))
print("dot with a vector: " .. table.concat(dot_product:totable(), ", "))
assert(dot_product:get(1) == 6 and dot_product:get(2) == 15)
local inner_product = numlua.inner(a, a)
print("inner product shape: " ..
  table.concat(numlua.shape(inner_product), " x "))
assert(inner_product:get(1, 1) == 14 and inner_product:get(2, 2) == 77)
print("tensordot:\n" .. numlua.tensordot(a,
  numlua.array({ { 1, 1 }, { 1, 1 }, { 1, 1 } }, { dtype = "int64" }), 1)
  :format())
print("einsum:\n" .. numlua.einsum("ij,jk->ik", a,
  numlua.array({ { 1, 0 }, { 0, 1 }, { 1, 1 } }, { dtype = "int64" }))
  :format())
local outer_product = numlua.outer(numlua.array({ 1, 2 }),
  numlua.array({ 3, 4 }))
print("outer product:\n" .. outer_product:format())
assert(outer_product:get(2, 1) == 6)
local cross_product = numlua.cross(numlua.array({ 1, 2, 3 }),
  numlua.array({ 4, 5, 6 }))
print("cross product: " .. table.concat(cross_product:totable(), ", "))
assert(cross_product:get(1) == -3 and cross_product:get(3) == -3)

heading("Matrix multiply")
local weights = numlua.array({
  { 1.0, -1.0 },
  { 0.5, 2.0 },
  { 3.0, 0.0 },
})
local product = numlua.matmul(numlua.astype(a, "float32"), weights)
assert(numlua.dtype(product) == "float32")
print(product:format())
local same_weights = numlua.astype(weights, "float32", nil, "no", false)
assert(same_weights == weights)
print("astype unsafe: " ..
  numlua.astype(weights, "int32", nil, "unsafe"):format())
local casted = numlua.zeros(2, { dtype = "int64" })
numlua.copyto(casted, numlua.array({ 1.5, 2.5 }), nil, "unsafe")
print("copyto casting: " .. casted:format())
print("count_nonzero keepdims:\n" .. numlua.count_nonzero(
  numlua.array({ { 1, 0 }, { 2, 3 } }), 2, true):format())

heading("Linear algebra facade")
local la = numlua.linalg
local square = numlua.array({ { 4.0, 7.0 }, { 2.0, 6.0 } },
  { dtype = "float64" })
print("det = " .. tostring(la.det(square):item()))
print("norm = " .. tostring(la.norm(square):item()))
print("inverse:\n" .. la.inv(square):format())
local u, s, vh = la.svd(square, false)
print("svd shapes = " .. table.concat(numlua.shape(u), "x") .. ", " ..
  table.concat(numlua.shape(s), "x") .. ", " ..
  table.concat(numlua.shape(vh), "x"))
print("vdot = " .. tostring(la.vdot(numlua.array({ 1, 2 }),
  numlua.array({ 3, 4 })):item()))
print("matrix_rank = " .. tostring(la.matrix_rank(square):item()))
local sign, logdet = la.slogdet(square)
print("slogdet = " .. tostring(sign) .. ", " .. tostring(logdet))
print("multi_dot:\n" .. la.multi_dot({
  numlua.array({ { 1.0, 2.0 } }), numlua.array({ { 1.0 }, { 2.0 } }),
}):format())
print("kron: " .. table.concat(la.kron(numlua.array({ 1, 2 }),
  numlua.array({ 3, 4 })):totable(), ", "))
print("cholesky:\n" .. la.cholesky(numlua.array({
  { 4.0, 2.0 }, { 2.0, 3.0 },
}, { dtype = "float64" })):format())
local eigenvalues = la.eigvalsh(numlua.array({
  { 1.0, 0.0 }, { 0.0, 3.0 },
}, { dtype = "float64" }))
print("eigvalsh: " .. table.concat(eigenvalues:totable(), ", "))
print("matrix_power:\n" .. la.matrix_power(numlua.array({
  { 1.0, 1.0 }, { 0.0, 1.0 },
}, { dtype = "float64" }), 3):format())
print("cond = " .. tostring(la.cond(square):item()))
local p, l, u = la.lu(square)
print("lu shapes: " .. table.concat(numlua.shape(p), "x") .. ", " ..
  table.concat(numlua.shape(l), "x") .. ", " ..
  table.concat(numlua.shape(u), "x"))
print("lu_solve: " .. table.concat(la.lu_solve(p, l, u,
  numlua.array({ 1.0, 2.0 }, { dtype = "float64" })):totable(), ", "))
print("svdvals: " .. table.concat(la.svdvals(square):totable(), ", "))
print("vector_norm = " .. tostring(la.vector_norm(square):item()))
local tensor_identity = numlua.eye(4, { dtype = "float64" }):reshape(2, 2, 2, 2)
print("tensorinv shape: " ..
  table.concat(numlua.shape(la.tensorinv(tensor_identity)), " x "))
print("tensorinv negative ind: " ..
  table.concat(numlua.shape(la.tensorinv(tensor_identity, -2)), " x "))
print("tensorsolve:\n" .. la.tensorsolve(tensor_identity,
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })):format())
print("tensorsolve axes:\n" .. la.tensorsolve(tensor_identity,
  numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" }),
  { 1, 2, 3, 4 }):format())
print("norm axes: " .. table.concat(la.norm(numlua.ones(2, 2, 2), 2,
  { 1, 2 }):totable(), ", "))
print("norm matrix: " .. tostring(la.norm(
  numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } }), 1, { 1, 2 }):item()))
local stacked = numlua.array({
  { { 2, 0 }, { 0, 4 } }, { { 3, 0 }, { 0, 5 } },
}, { dtype = "float64" })
print("batched det: " .. table.concat(la.det(stacked):totable(), ", "))
print("batched svdvals shape: " ..
  table.concat(numlua.shape(la.svdvals(stacked)), " x "))
print("batched solve:\n" .. la.solve(stacked,
  numlua.array({ { 2, 8 }, { 3, 10 } }, { dtype = "float64" })):format())
local qb, rb = la.qr(stacked)
print("batched qr shapes: " .. table.concat(numlua.shape(qb), "x") .. "/" ..
  table.concat(numlua.shape(rb), "x"))
print("batched cond: " .. table.concat(la.cond(stacked):totable(), ", "))
print("batched rank: " .. table.concat(la.matrix_rank(stacked):totable(), ", "))
print("batched pinv:\n" .. la.pinv(stacked):format())
print("batched lstsq:\n" .. la.lstsq(stacked,
  numlua.array({ { 2, 8 }, { 3, 10 } }, { dtype = "float64" })):format())
print("batched matrix_norm: " ..
  table.concat(la.matrix_norm(stacked):totable(), ", "))
print("matrix_norm keepdims: " ..
  table.concat(numlua.shape(la.matrix_norm(stacked, "fro", true)), " x "))
print("matrix_norm axis pair: " ..
  table.concat(la.matrix_norm(numlua.arange(1, 25):reshape(2, 3, 4),
    "fro", false, { 1, 3 }):totable(), ", "))
print("batched multi_dot:\n" .. la.multi_dot({ stacked, stacked }):format())
print("linalg matvec: " .. table.concat(la.matvec(
  numlua.array({ { 1, 2 }, { 3, 4 } }), numlua.array({ 1, 1 })):totable(),
  ", "))
print("linalg vecmat: " .. table.concat(la.vecmat(
  numlua.array({ 1, 2 }), numlua.array({ { 1, 2 }, { 3, 4 } })):totable(),
  ", "))
print("matrix_transpose:\n" .. numlua.matrix_transpose(
  numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } })):format())
print("permute_dims:\n" .. numlua.permute_dims(
  numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } }), { 2, 1 }):format())
local bp, bl, bu = la.lu(stacked)
print("batched lu_solve:\n" .. la.lu_solve(bp, bl, bu,
  numlua.array({ { 2, 8 }, { 3, 10 } }, { dtype = "float64" })):format())

heading("Predicates and selection")
local values = numlua.array({ -2.0, -0.5, 0.0, 0.5, 2.0 })
print("clipped:\n" .. numlua.clip(values, -1, 1):format())
print("predicates: " .. tostring(numlua.isrealobj(values)) .. "/" ..
  tostring(numlua.isscalar(1)) .. "/" .. tostring(numlua.isfortran(values)))
print("issubdtype: " .. tostring(numlua.issubdtype("int64", "integer")))
print("typename/sctype2char: " .. numlua.typename("i") .. "/" ..
  numlua.sctype2char("float64"))
print("common_type: " .. numlua.common_type("int32", "float32"))
print("dtype meta: " .. tostring(numlua.issctype("int32")) .. "/" ..
  numlua.maximum_sctype("int8") .. "/" .. numlua.mintypecode({ "b", "h" }) ..
  "/" .. numlua.find_common_type({ "int32" }, { "float32" }))
print("iinfo/finfo: " .. tostring(numlua.iinfo("int8").max) .. "/" ..
  tostring(numlua.finfo("float32").eps))
print("can_cast same_kind: " ..
  tostring(numlua.can_cast("int64", "int8", "same_kind")))
print("nextafter/spacing tensors: " .. table.concat(numlua.nextafter(
  numlua.array({ 1, 1, 0 }, { dtype = "float64" }),
  numlua.array({ 2, 0, 1 }, { dtype = "float64" })):totable(), ", ") .. "/" ..
  table.concat(numlua.spacing(numlua.array({ 1, -1 },
    { dtype = "float64" })):totable(), ", "))
print("positive values selected:\n" ..
  numlua.where(values:gt(0), values, 0):format())
print("choose: " .. table.concat(numlua.choose(
  numlua.array({ 0, 1, 0 }, { dtype = "int64" }), { 5, 7 }):totable(), ", "))
print("choose wrap: " .. table.concat(numlua.choose(
  numlua.array({ -1, 2 }, { dtype = "int64" }), { 5, 7 },
  "wrap"):totable(), ", "))
print("extract: " .. table.concat(numlua.extract(
  numlua.array({ true, false, true }, { dtype = "bool" }), values):totable(),
  ", "))
print("piecewise:\n" .. numlua.piecewise(values, {
  values:lt(0), values:gt(0),
}, { function(value) return numlua.negative(value) end,
     function(value) return value:mul(2) end }, 0):format())
print("nonzeros = " .. tostring(numlua.count_nonzero(values):item()))
print("any positive = " .. tostring(numlua.any(values:gt(0)):item()))
print("all above -3 = " .. tostring(numlua.all(values:gt(-3)):item()))
print("isnan mask:\n" .. numlua.isnan(values):format())
print("isclose against itself: " ..
  tostring(numlua.allclose(values, values)))
print("isclose table tolerances:\n" .. numlua.isclose(
  numlua.array({ 1.0, 2.0 }), numlua.array({ 1.1, 2.1 }),
  { 0.2, 0.01 }, 0):format())
print("array_equiv scalar: " .. tostring(numlua.array_equiv(1, numlua.ones(3))))
assert(numlua.array_equal(numlua.array({ 1, 2 }), numlua.array({ 1, 2 })))

local edited = numlua.arange(6)
numlua.put(edited, { 1, 6 }, { 10, 60 })
numlua.put(edited, { 9 }, -1, "wrap")
print("after put:\n" .. edited:format())
assert(edited:get(1) == 10 and edited:get(3) == -1 and edited:get(6) == 60)
local copied = numlua.zeros(2, 2)
numlua.copyto(copied, numlua.array({ { 1, 2 } }))
print("copyto:\n" .. copied:format())
numlua.putmask(copied, copied:gt(1), 0)
print("putmask:\n" .. copied:format())
numlua.place(copied, numlua.array({ true, false, false, true }), { 7, 8 })
print("place:\n" .. copied:format())
numlua.fill_diagonal(copied, 9)
print("fill_diagonal:\n" .. copied:format())
local batched_diagonal = numlua.zeros(2, 2, 2)
numlua.fill_diagonal(batched_diagonal, 5)
print("fill_diagonal 3-D:\n" .. batched_diagonal:format())
numlua.copyto(copied, numlua.array({ { 1, 1 }, { 1, 1 } }),
  copied:eq(9))
print("copyto where:\n" .. copied:format())
local cloned = numlua.copy(copied)
local contiguous = numlua.ascontiguousarray(cloned:t())
print("copy/contiguous shapes: " .. table.concat(numlua.shape(contiguous), " x "))

local matrix = numlua.array({ { 10, 30, 20 }, { 60, 40, 50 } })
local sorted = numlua.take_along_axis(matrix, numlua.argsort(matrix, 2), 2)
print("argsort + take_along_axis:\n" .. sorted:format())
print("take_along_axis table:\n" .. numlua.take_along_axis(
  matrix, { { 2, 1 }, { 2, 1 } }, 2):format())
assert(sorted:equal(numlua.array({ { 10, 20, 30 }, { 40, 50, 60 } })))

print("sort values:\n" .. numlua.sort(matrix):format())
assert(numlua.sort(matrix):equal(sorted))
print("stable argsort: " .. table.concat(numlua.argsort(
  numlua.array({ 2, 1, 2, 1 }), nil, false, true):totable(), ", "))
print("msort:\n" .. numlua.msort(matrix):format())
print("partition:\n" .. numlua.partition(matrix, 1, 2):format())
print("partition kth=-1: " .. numlua.partition(
  numlua.array({ 3, 1, 2 }), -1):format())
assert(numlua.partition(matrix, 1, 2):equal(sorted))
print("indices shape: " ..
  table.concat(numlua.shape(numlua.indices({ 2, 3 })), " x "))
local sparse_rows, sparse_columns = numlua.indices({ 2, 3 }, {
  sparse = true,
})
print("sparse indices shapes: " ..
  table.concat(numlua.shape(sparse_rows), "x") .. "/" ..
  table.concat(numlua.shape(sparse_columns), "x"))
local lower_rows, lower_columns = numlua.tril_indices(3)
print("tril rows: " .. table.concat(lower_rows:totable(), ", ") ..
  " columns: " .. table.concat(lower_columns:totable(), ", "))
local from_rows, from_columns = numlua.tril_indices_from(matrix)
print("tril_indices_from shape: " ..
  tostring(from_rows:numel()) .. "/" .. tostring(from_columns:numel()))
local mask_rows, mask_columns = numlua.mask_indices(3, function(mask, k)
  return numlua.triu(mask, k):ne(0)
end)
print("mask_indices shape: " ..
  tostring(mask_rows:numel()) .. "/" .. tostring(mask_columns:numel()))
local negative_take = numlua.take(matrix,
  numlua.array({ -1 }, { dtype = "int64" }))
print("take last flat element: " .. tostring(negative_take:item()))
assert(negative_take:item() == 50)
print("take wrap: " .. table.concat(numlua.take(
  numlua.array({ 10, 20, 30 }),
  numlua.array({ 4, 5 }, { dtype = "int64" }), nil, "wrap"):totable(),
  ", "))
print("take table: " .. table.concat(numlua.take(
  numlua.array({ 10, 20, 30 }), { 1, 3 }):totable(), ", "))
local xor_values, xor_indices = numlua.setxor1d(
  numlua.array({ 1, 2 }), numlua.array({ 2, 3 }), false, true)
print("setxor1d indices: " .. table.concat(xor_values:totable(), ", ") ..
  " | " .. table.concat(xor_indices:totable(), ", "))
local written = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } })
numlua.put_along_axis(written,
  numlua.array({ { 1 }, { 3 } }, { dtype = "int64" }),
  numlua.array({ { 10 }, { 60 } }), 2)
print("put_along_axis:\n" .. written:format())
print("delete: " .. table.concat(numlua.delete(
  numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } }), 2, 2):reshape(-1)
  :totable(), ", "))
print("delete mask: " .. table.concat(numlua.delete(
  numlua.array({ 1, 2, 3 }), { true, false, true }):totable(), ", "))
print("delete slice: " .. table.concat(numlua.delete(
  numlua.array({ 1, 2, 3, 4, 5 }), numlua.slice(2, 4)):totable(), ", "))
print("insert: " .. table.concat(numlua.insert(
  numlua.array({ 1, 2, 3 }), 2, 9):totable(), ", "))
print("insert multiple: " .. table.concat(numlua.insert(
  numlua.array({ 1, 2, 3 }), { 1, 3 }, { 9, 8 }):totable(), ", "))
print("insert slice: " .. table.concat(numlua.insert(
  numlua.array({ 1, 2, 3 }), numlua.slice(1, 2), { 9, 8 }):totable(),
  ", "))
print("insert append slice: " .. table.concat(numlua.insert(
  numlua.array({ 1, 2 }), numlua.slice(3, 3), { 7 }):totable(), ", "))
print("trim_zeros: " .. table.concat(numlua.trim_zeros(
  numlua.array({ 0, 1, 2, 0 })):totable(), ", "))

local unique_values, unique_counts = numlua.unique(
  numlua.array({ 3, 1, 3, 2 }), { return_counts = true })
print("unique values:\n" .. unique_values:format())
print("unique counts:\n" .. unique_counts:format())
assert(unique_values:equal(numlua.array({ 1, 2, 3 })))
print("intersect1d: " .. table.concat(numlua.intersect1d(
  { 3, 1, 2 }, { 2, 3, 4 }):totable(), ", "))
print("intersect1d assume_unique: " .. table.concat(numlua.intersect1d(
  { 2, 1, 2 }, { 2 }, true):totable(), ", "))
local common, left_at, right_at = numlua.intersect1d(
  { 3, 1, 2 }, { 2, 3 }, false, true)
print("intersect1d indices: " .. table.concat(common:totable(), ", ") ..
  " | " .. table.concat(left_at:totable(), ", ") .. " | " ..
  table.concat(right_at:totable(), ", "))
print("unique axis 1:\n" .. numlua.unique(
  numlua.array({ { 1, 2 }, { 1, 2 }, { 3, 4 } }), { axis = 1 }):format())
local uv, ui, uinv, uc = numlua.unique_all(numlua.array({ 3, 1, 3 }))
print("unique_all: " .. table.concat(uv:totable(), ", ") .. " | " ..
  table.concat(ui:totable(), ", ") .. " | " ..
  table.concat(uinv:totable(), ", ") .. " | " ..
  table.concat(uc:totable(), ", "))
local nan_unique, nan_counts = numlua.unique_counts(
  numlua.array({ 0 / 0, 0 / 0, 1 }, { dtype = "float64" }), nil, true)
print("unique equal_nan: " .. tostring(nan_unique:numel()) .. " values, " ..
  tostring(nan_counts:sum():item()) .. " entries")
print("concat:\n" .. numlua.concat({
  numlua.array({ { 1, 2 } }), numlua.array({ { 3, 4 } }),
}):format())
print("vecdot: " .. numlua.vecdot(numlua.array({ 1, 2, 3 }),
  numlua.array({ 4, 5, 6 })):format())
print("unstack: " .. #numlua.unstack(
  numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } }), 2))
print("sliding_window_view:\n" .. numlua.sliding_window_view(
  numlua.array({ 1, 2, 3, 4 }), 2):format())
local windows = numlua.sliding_window_view(numlua.array({
  { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 },
}), { 2, 2 })
print("sliding_window_view 2-D shape: " ..
  table.concat(numlua.shape(windows), " x "))
local info = numlua.broadcast(numlua.zeros(2, 1), numlua.zeros(3))
print("broadcast shape: " .. table.concat(info.shape, " x "))
print("broadcast table shape: " .. table.concat(
  numlua.broadcast({ 1, 2 }, { { 3 }, { 4 } }).shape, " x "))
print("broadcast_to table:\n" .. numlua.broadcast_to(
  { 1, 2 }, { 2, 2 }):format())
print("atleast_2d table:\n" .. numlua.atleast_2d({ 1, 2 }):format())
print("reshape table:\n" .. numlua.reshape({ 1, 2, 3, 4 },
  { 2, 2 }):format())
print("broadcast iter: " .. table.concat(info.iter(), ", "))
local iterator, reset = numlua.nditer(numlua.array({ 7, 8 }))
print("nditer: " .. tostring(iterator()) .. ", " .. tostring(iterator()))
reset()
local multi = numlua.nditer(numlua.array({ { 1, 2 }, { 3, 4 } }),
  { order = "F", multi_index = true })
local value, index = multi()
print("nditer multi: " .. tostring(value) .. " at " ..
  table.concat(index, "x"))

print("digitize: " .. table.concat(numlua.digitize(
  numlua.array({ 0, 2, 4, 6 }), numlua.array({ 1, 3, 5 })):totable(), ", "))
print("searchsorted with sorter: " .. table.concat(numlua.searchsorted(
  numlua.array({ 3, 1, 2 }), numlua.array({ 1, 2 }), "left",
  numlua.argsort(numlua.array({ 3, 1, 2 }))):totable(), ", "))
local coordinates = numlua.argwhere(matrix:gt(25))
print("argwhere above 25:\n" .. coordinates:format())
assert(numlua.dtype(coordinates) == "int64")

heading("Elementwise ufuncs")
local roots = numlua.sqrt(numlua.array({ 1.0, 4.0, 9.0 }))
print("square roots:\n" .. roots:format())
print("scaled and shifted:\n" ..
  numlua.add(numlua.multiply(roots, 2), 1):format())
print("maximum with scalar 2.5:\n" .. numlua.maximum(roots, 2.5):format())
assert(numlua.dtype(numlua.sqrt(numlua.arange(1, 4))) == "float32")
print("deg2rad: " .. table.concat(numlua.deg2rad(
  numlua.array({ 0, 180 })):totable(), ", "))
print("sinc: " .. table.concat(numlua.sinc(
  numlua.array({ 0, 1 })):totable(), ", "))
print("expm1/cbrt: " ..
  table.concat(numlua.expm1(numlua.array({ 1e-6, 1 })):totable(), ", ") ..
  "/" .. table.concat(numlua.cbrt(numlua.array({ -27, 8 })):totable(), ", "))
print("logaddexp: " .. tostring(numlua.logaddexp(0, 0):item()) ..
  "/" .. tostring(numlua.logaddexp2(0, 0):item()))
print("copysign/ldexp: " ..
  table.concat(numlua.copysign(numlua.array({ 3, -3 }),
    numlua.array({ -2, 2 })):totable(), ", ") .. "/" ..
  table.concat(numlua.ldexp(numlua.array({ 3, 1 }),
    numlua.array({ 2, -2 })):totable(), ", "))
print("trig: " .. tostring(numlua.tan(math.pi / 4):item()) .. "/" ..
  tostring(numlua.asin(1):item()) .. "/" .. tostring(numlua.atan2(1, 1):item()))
print("hyperbolic: " .. tostring(numlua.sinh(0):item()) .. "/" ..
  tostring(numlua.cosh(0):item()))
print("exp2/log2/log10: " .. tostring(numlua.exp2(3):item()) .. "/" ..
  tostring(numlua.log2(8):item()) .. "/" .. tostring(numlua.log10(100):item()))
print("inverse hyperbolic: " .. tostring(numlua.asinh(1):item()) .. "/" ..
  tostring(numlua.acosh(1):item()) .. "/" .. tostring(numlua.atanh(0):item()))
local frac, intpart = numlua.modf(numlua.array({ -1.25, 2.5 }))
print("modf: " .. table.concat(frac:totable(), ", ") .. " | " ..
  table.concat(intpart:totable(), ", "))
local mantissa, exponent = numlua.frexp(numlua.array({ 8, 0.5 }))
print("frexp: " .. table.concat(mantissa:totable(), ", ") .. " | " ..
  table.concat(exponent:totable(), ", "))
print("fmin/fmax: " ..
  table.concat(numlua.fmin(numlua.array({ 1, 0 / 0, 3 }),
    numlua.array({ 2, 2, 0 / 0 })):totable(), ", ") .. "/" ..
  table.concat(numlua.fmax(numlua.array({ 1, 0 / 0, 3 }),
    numlua.array({ 2, 2, 0 / 0 })):totable(), ", "))
local signs = numlua.signbit(numlua.array({ -1, 0, 1 })):totable()
for index = 1, #signs do signs[index] = tostring(signs[index]) end
print("signbit: " .. table.concat(signs, ", "))
local quotient, remainder = numlua.divmod(numlua.array({ 7, -7 },
  { dtype = "int32" }), 3)
print("divmod: " .. table.concat(quotient:totable(), ", ") .. " | " ..
  table.concat(remainder:totable(), ", "))
print("gcd/lcm: " .. tostring(numlua.gcd(
  numlua.array({ 12 }, { dtype = "int16" }), 18):item()) .. "/" ..
  tostring(numlua.lcm(numlua.array({ 12 }, { dtype = "int16" }), 18):item()))
print("convolve/correlate: " ..
  table.concat(numlua.convolve(numlua.array({ 1, 2, 3 }),
    numlua.array({ 1, 1 })):totable(), ", ") .. "/" ..
  table.concat(numlua.correlate(numlua.array({ 1, 2, 3 }),
    numlua.array({ 1, 2 })):totable(), ", "))
print("i0/nextafter: " .. tostring(numlua.i0(1):item()) .. "/" ..
  tostring(numlua.nextafter(1, 2) - 1) .. "/" .. tostring(numlua.spacing(1)))

local special = numlua.array({ 1, math.huge, -math.huge, 0 / 0 })
print("isinf:\n" .. numlua.isinf(special):format())
print("isfinite:\n" .. numlua.isfinite(special):format())
print("floor/ceil/round:\n" .. numlua.floor(numlua.array({ 1.5, -1.5 }))
  :format() .. numlua.ceil(numlua.array({ 1.5, -1.5 })):format() ..
  numlua.round(numlua.array({ 1.5, 2.5 })):format())
print("logical_and:\n" ..
  numlua.logical_and(numlua.array({ 1, 0, 2 }), true):format())
print("nan_to_num:\n" ..
  numlua.nan_to_num(numlua.array({ 0 / 0, math.huge }), 7, 8, 9):format())
print("nancumsum:\n" ..
  numlua.nancumsum(numlua.array({ 1, 0 / 0, 3 })):format())
print("isposinf/isneginf:\n" ..
  numlua.isposinf(numlua.array({ math.huge, -math.huge })):format() ..
  numlua.isneginf(numlua.array({ math.huge, -math.huge })):format())
print("hypot: " .. table.concat(numlua.hypot(
  numlua.array({ 3, 5 }), numlua.array({ 4, 12 })):totable(), ", "))
print("remainder: " .. table.concat(numlua.remainder(
  numlua.array({ 5, -5 }), 2):totable(), ", "))
print("heaviside: " .. table.concat(numlua.heaviside(
  numlua.array({ -1, 0, 1 }), 0.5):totable(), ", "))
print("unwrap:\n" .. numlua.unwrap(numlua.array({ 0, 3.5, 7 })):format())
print("interp: " .. tostring(numlua.interp(2,
  numlua.array({ 1, 3, 5 }), numlua.array({ 10, 30, 50 })):item()))
print("interp period: " .. tostring(numlua.interp(7,
  numlua.array({ 1, 3, 5 }), numlua.array({ 10, 30, 50 }), nil, nil,
  4):item()))

heading(".npy round-trip")
local path = root .. "/examples/.basic-demo.npy"
assert(numlua.save(path, product))
local restored = numlua.load(path)
assert(restored:equal(product))
assert(numlua.dtype(restored) == numlua.dtype(product))
print("restored " .. tostring(restored:nbytes()) .. " payload bytes from " .. path)
os.remove(path)

local v3_path = root .. "/examples/.basic-demo-v3.npy"
assert(numlua.save(v3_path, product, {
  version = 3, allow_pickle = false, fix_imports = false,
}))
assert(numlua.load(v3_path, {
  allow_pickle = false, max_header_size = 1000,
}):equal(product))
print("restored the same tensor from a v3.0 header")
os.remove(v3_path)

local handle = assert(io.open(path, "w+b"))
assert(numlua.save(handle, product))
handle:seek("set", 0)
assert(numlua.load(handle):equal(product))
assert(io.type(handle) == "file")
handle:close()
print("restored the same tensor through an open file handle")
os.remove(path)

local npz_path = root .. "/examples/.basic-demo.npz"
local npz_handle = assert(io.open(npz_path, "w+b"))
assert(numlua.savez(npz_handle, { block = product }, {
  allow_pickle = false, fix_imports = false,
}))
npz_handle:seek("set", 0)
local archive = numlua.loadz(npz_handle, {
  allow_pickle = false, max_header_size = 1000,
})
assert(archive.block:equal(product))
assert(io.type(npz_handle) == "file")
npz_handle:close()
print("restored the same tensor from an .npz file handle")
local auto_archive = numlua.load(npz_path)
print("auto-loaded npz member: " .. tostring(auto_archive.block:get(1, 1)))
os.remove(npz_path)

heading("Raw binary round-trip")
local raw_path = root .. "/examples/.basic-demo.bin"
local raw_input = numlua.array({ 1, 2, 3 }, { dtype = "int32" })
assert(numlua.tofile(raw_path, raw_input))
local raw_restored = numlua.fromfile(raw_path,
  { dtype = "int32", like = {} })
assert(raw_restored:equal(raw_input))
print("restored " .. tostring(raw_restored:numel()) ..
  " int32 values from " .. raw_path)
os.remove(raw_path)

local raw_text_path = root .. "/examples/.basic-demo-raw.txt"
assert(numlua.tofile(raw_text_path, raw_input, { sep = "," }))
local raw_text_restored = numlua.fromfile(raw_text_path,
  { dtype = "int32", sep = "," })
assert(raw_text_restored:equal(raw_input))
print("restored int32 values from comma-separated text")
os.remove(raw_text_path)

heading("Text/CSV round-trip")
local text_path = root .. "/examples/.basic-demo.csv"
assert(numlua.savetxt(text_path, product, { delimiter = "," }))
local text_restored = numlua.loadtxt(text_path, { delimiter = "," })
assert(text_restored:equal(product))
print("restored " .. tostring(text_restored:numel()) ..
  " values from " .. text_path)
os.remove(text_path)

local quoted_path = root .. "/examples/.basic-demo-quoted.csv"
local quoted_handle = assert(io.open(quoted_path, "w"))
assert(quoted_handle:write("\"1.5\",\"2.5\"\n\"3.5\",\"4.5\"\n"))
quoted_handle:close()
local quoted = numlua.loadtxt(quoted_path, {
  delimiter = ",",
  quotechar = "\"",
})
print("quoted CSV:\n" .. quoted:format())
assert(quoted:get(1, 1) == 1.5 and quoted:get(2, 2) == 4.5)
os.remove(quoted_path)

local bool_path = root .. "/examples/.basic-demo-bool.txt"
local bool_values = numlua.array({ { true, false }, { false, true } })
assert(numlua.savetxt(bool_path, bool_values))
local bool_loaded = numlua.loadtxt(bool_path, { dtype = "bool" })
print("bool text:\n" .. bool_loaded:format())
assert(bool_loaded:equal(bool_values))
os.remove(bool_path)

local regex_path = root .. "/examples/.basic-demo-regex.txt"
local regex_handle = assert(io.open(regex_path, "w"))
regex_handle:write("x=1; y=2; z=30")
regex_handle:close()
print("fromregex: " .. table.concat(numlua.fromregex(
  regex_path, "(%d+)", "int64"):totable(), ", "))
print("fromregex multi: " .. table.concat(numlua.fromregex(
  regex_path, "(%d+); y=(%d+)", { "int64", "int64" }):reshape(-1):totable(),
  ", "))
os.remove(regex_path)
print("fromstring: " .. table.concat(numlua.fromstring(
  "1 2 3", "int64", nil, " "):totable(), ", "))
print("frombuffer: " .. table.concat(numlua.frombuffer(
  "\1\2\255", "uint8"):totable(), ", "))
print("frombuffer int16: " .. table.concat(numlua.frombuffer(
  "\1\0\255\255", "int16"):totable(), ", "))
print("frombuffer float32: " .. tostring(numlua.frombuffer(
  "\0\0\128\63", "float32"):item()))
print("frombuffer <f4: " .. tostring(numlua.frombuffer(
  "\0\0\128\63", "<f4"):item()))
print("frombuffer >i2: " .. tostring(numlua.frombuffer(
  "\0\1", ">i2"):item()))
print("tobytes float32 length: " .. #numlua.tobytes(numlua.array(
  { 1.0, 2.0 }, { dtype = "float32" })))
print("tobytes F: " .. string.byte(
  numlua.tobytes(numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "uint8" }), "F"), 2))
local genfromtxt_path = root .. "/examples/.basic-demo-missing.csv"
local missing_handle = assert(io.open(genfromtxt_path, "w"))
assert(missing_handle:write("1,NA\n2,3\n"))
missing_handle:close()
local filled = numlua.genfromtxt(genfromtxt_path, {
  delimiter = ",",
  missing_values = "NA",
  filling_values = -1,
})
print("genfromtxt filled missing value: " .. tostring(filled:get(1, 2)))
assert(filled:get(1, 2) == -1 and filled:get(2, 2) == 3)
local named = numlua.genfromtxt(genfromtxt_path, {
  delimiter = ",", missing_values = "NA", filling_values = 0,
  names = { "left", "right" },
})
print("genfromtxt names: " .. table.concat(named.left:totable(), ", "))
local header_handle = assert(io.open(genfromtxt_path, "w"))
assert(header_handle:write("left,right\n1,2\n3,4\n"))
header_handle:close()
local header_named = numlua.ndfromtxt(genfromtxt_path, {
  delimiter = ",", dtype = "int64", names = true,
})
print("genfromtxt header names: " ..
  table.concat(header_named.left:totable(), ", "))
local csv_named = numlua.recfromcsv(genfromtxt_path)
print("recfromcsv names: " ..
  table.concat(csv_named.right:totable(), ", "))
local option_handle = assert(io.open(genfromtxt_path, "w"))
assert(option_handle:write('" 1 "," 2 "\n" 3 "," 4 "\n'))
option_handle:close()
local stripped = numlua.genfromtxt(genfromtxt_path, {
  delimiter = ",", quotechar = '"', autostrip = true, encoding = "UTF-8",
})
print("genfromtxt autostrip: " .. tostring(stripped:get(2, 2)))
os.remove(genfromtxt_path)

print("\nnumlua example finished successfully.")
