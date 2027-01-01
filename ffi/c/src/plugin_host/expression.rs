//! Expression function plugin registration and evaluation (`HOST_OP_REGISTER_EXPRESSION`,
//! `GUEST_OP_EXPR_EVAL`).

use std::sync::Arc;

use mln_engine::plugin::host::{convert_expr_result, eval_expr_arg};
use mln_plugin::{Color as PluginColor, ExprArg, ExprValue};
use mln_plugin_abi::json::{ExprCapabilityJson, ExprFunctionDescJson, ExprParamsJson, ExprTypeJson};
use mln_plugin_abi::wire::{
    ExprEvalReply, WireCanonicalTileId, WireExprArgRef, WireExprCamera, WireExprValue, WireLatLng,
    encode_expr_eval_req_into,
};
use mln_plugin_abi::{GuestOp, decode_json, decode_wire, pod};
use mln_style::error::ErrorKind;
use mln_style::expression::functions::{DynamicEvaluator, DynamicOverload, Params, RegisterError};
use mln_style::expression::{
    CameraContext, Dependency, EvaluationContext, EvaluationError, EvaluationResult, Expr, Type, Value,
};

use crate::error::Error;
use crate::plugin_host::{
    GuestTarget, HandleOwner, HostReply, ScratchBuf, abi_error, next_handle, parse_registration_target,
    wire_color_from_plugin, with_registration,
};
use crate::process_exit;

const MAX_OVERLOADS: usize = 256;

fn eval_and_write_arg(
    expr: &Expr,
    cx: &EvaluationContext<'_>,
    w: &mut mln_wire::Writer<'_>,
) -> Result<(), EvaluationError> {
    let arg = eval_expr_arg(expr, cx)?;
    match arg.as_expr_arg() {
        ExprArg::Null => WireExprArgRef::Null.write(w),
        ExprArg::Bool(b) => WireExprArgRef::Bool(b).write(w),
        ExprArg::Number(n) => WireExprArgRef::Number(n).write(w),
        ExprArg::String(s) => WireExprArgRef::String(s).write(w),
        ExprArg::Color(c) => WireExprArgRef::Color(wire_color_from_plugin(c)).write(w),
        ExprArg::ArrayJson(json) => WireExprArgRef::ArrayJson(json).write(w),
        ExprArg::ObjectJson(json) => WireExprArgRef::ObjectJson(json).write(w),
    }
    Ok(())
}

fn from_camera(camera: CameraContext) -> WireExprCamera {
    WireExprCamera {
        zoom: camera.zoom,
        bearing: camera.bearing,
        pitch: camera.pitch,
        roll: camera.roll,
        field_of_view: camera.field_of_view,
        center: WireLatLng { latitude: camera.center.latitude(), longitude: camera.center.longitude() },
        center_altitude: camera.center_altitude,
        viewport_width: camera.viewport_width,
        viewport_height: camera.viewport_height,
        meters_per_pixel: camera.meters_per_pixel,
        is_globe: camera.is_globe,
    }
}

fn convert_type(ty: &ExprTypeJson, field: &str) -> Result<Type, Error> {
    Ok(match ty {
        ExprTypeJson::Null => Type::Null,
        ExprTypeJson::Boolean => Type::Boolean,
        ExprTypeJson::Number => Type::Number,
        ExprTypeJson::String => Type::String,
        ExprTypeJson::Color => Type::Color,
        ExprTypeJson::Object => Type::Object,
        ExprTypeJson::Value => Type::Value,
        ExprTypeJson::Array { item, len } => {
            if matches!(item.as_ref(), ExprTypeJson::Array { .. }) {
                return Err(Error::invalid_argument(format!("{field}: nested arrays are not supported")));
            }
            let item_ty = convert_type(item, field)?;
            match len {
                None | Some(0) => Type::array(item_ty),
                Some(count) => Type::array_n(item_ty, *count as usize),
            }
        }
    })
}

fn convert_capabilities(caps: &[ExprCapabilityJson]) -> Dependency {
    let mut deps = Dependency::NONE;
    for cap in caps {
        match cap {
            ExprCapabilityJson::Camera => deps |= Dependency::CAMERA,
            ExprCapabilityJson::Host => deps |= Dependency::HOST,
            ExprCapabilityJson::Tile => deps |= Dependency::TILE,
            ExprCapabilityJson::Feature => deps |= Dependency::FEATURE,
        }
    }
    deps
}

fn map_register_error(err: RegisterError) -> Error {
    match err {
        RegisterError::Duplicate(name) => {
            Error::new(ErrorKind::AlreadyExists, format!("expression function '{name}' is already registered"))
        }
        other => Error::invalid_argument(other.to_string()),
    }
}

struct PluginEvaluator {
    registration_id: u64,
    target: Arc<GuestTarget>,
    overload_index: u32,
    result_type: Type,
    dependencies: Dependency,
}

impl std::fmt::Debug for PluginEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[derive(Debug)]
        #[expect(dead_code, reason = "fields exist for derived Debug formatting")]
        struct PluginEvaluator {
            registration_id: u64,
            overload_index: u32,
        }
        std::fmt::Debug::fmt(
            &PluginEvaluator { registration_id: self.registration_id, overload_index: self.overload_index },
            f,
        )
    }
}

impl DynamicEvaluator for PluginEvaluator {
    fn evaluate(&self, args: &[Expr], cx: &EvaluationContext<'_>) -> EvaluationResult {
        if process_exit::exiting() {
            return Err(EvaluationError::new("process is exiting"));
        }
        let camera = self.dependencies.intersects(Dependency::CAMERA).then_some(cx.camera).flatten().map(from_camera);
        let tile = self
            .dependencies
            .intersects(Dependency::TILE)
            .then_some(cx.canonical)
            .flatten()
            .map(|id| WireCanonicalTileId { z: u32::from(id.z), x: id.x, y: id.y });
        let mut req_buf = ScratchBuf::take();
        encode_expr_eval_req_into(
            req_buf.vec_mut(),
            self.overload_index,
            args.len(),
            |w| {
                for expr in args {
                    eval_and_write_arg(expr, cx, w)?;
                }
                Ok(())
            },
            camera,
            tile,
        )
        .map_err(|err| EvaluationError::new(err.to_string()))??;
        let eval_outcome: EvaluationResult = self
            .target
            .invoke_isolated_with(GuestOp::ExprEval, self.registration_id, &req_buf, &[], |reply, _| {
                if reply.is_empty() {
                    return Ok(Ok(Value::Null));
                }
                let decoded: ExprEvalReply = match decode_wire(reply) {
                    Ok(v) => v,
                    Err(err) => return Ok(Err(EvaluationError::new(err.to_string()))),
                };
                let outcome = match decoded {
                    ExprEvalReply::Err(message) => Err(EvaluationError::new(message)),
                    ExprEvalReply::Ok(val) => {
                        let expr_val = match val {
                            WireExprValue::Null => ExprValue::Null,
                            WireExprValue::Bool(b) => ExprValue::Bool(b),
                            WireExprValue::Number(n) => ExprValue::Number(n),
                            WireExprValue::String(s) => ExprValue::String(s),
                            WireExprValue::Color(c) => ExprValue::Color(PluginColor::rgba(c.r, c.g, c.b, c.a)),
                            WireExprValue::Json(text) => ExprValue::Json(text),
                        };
                        convert_expr_result(expr_val, &self.result_type)
                    }
                };
                Ok(outcome)
            })
            .map_err(|err| EvaluationError::new(err.message().to_owned()))?;
        eval_outcome
    }
}

pub(crate) fn register_expression(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let desc: ExprFunctionDescJson = decode_json(req).map_err(abi_error)?;
    if desc.name.is_empty() {
        return Err(Error::invalid_argument("expression function name must not be empty"));
    }
    if desc.overloads.is_empty() || desc.overloads.len() > MAX_OVERLOADS {
        return Err(Error::invalid_argument(format!(
            "expression function '{}' must declare between 1 and {MAX_OVERLOADS} overloads",
            desc.name
        )));
    }

    let registration_id = next_handle();
    let target = parse_registration_target(owner, payload, registration_id, true)?;

    let mut overloads = Vec::with_capacity(desc.overloads.len());
    for (index, raw) in desc.overloads.iter().enumerate() {
        let result = convert_type(&raw.result, "overload.result")?;
        let dependencies = convert_capabilities(&raw.capabilities);
        let params = match &raw.params {
            ExprParamsJson::Fixed(items) => {
                let mut fixed = Vec::with_capacity(items.len());
                for item in items {
                    fixed.push(convert_type(item, "overload.params")?);
                }
                Params::Fixed(fixed)
            }
            ExprParamsJson::Varargs(item) => Params::Varargs(convert_type(item, "overload.params")?),
        };
        overloads.push(DynamicOverload {
            result: result.clone(),
            params,
            dependencies,
            eval: Arc::new(PluginEvaluator {
                registration_id,
                target: Arc::clone(&target),
                overload_index: index as u32,
                result_type: result,
                dependencies,
            }),
        });
    }

    let name = desc.name;
    with_registration(|builder, staged| {
        if staged.has_function(&name) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("expression function '{name}' is already registered"),
            ));
        }
        builder.functions().validate_dynamic(&name, &overloads).map_err(map_register_error)
    })?;

    Ok(HostReply::reply(pod::encode_u64(registration_id).to_vec()).with_on_commit(move || {
        with_registration(|builder, staged| {
            if staged.has_function(&name) {
                return Err(Error::new(
                    ErrorKind::AlreadyExists,
                    format!("expression function '{name}' is already registered"),
                ));
            }
            builder.functions().validate_dynamic(&name, &overloads).map_err(map_register_error)?;
            target.accept();
            staged.stage_expression(name, overloads, target);
            Ok(())
        })
    }))
}
