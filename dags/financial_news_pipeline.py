# dags/financial_news_pipeline.py
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python_operator import PythonOperator
import sys
import os
import json

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
#NEw
try:
    from ml.train_model import train_sentiment_model
    from agents.graph import analyze_financial_news
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Python path: {sys.path}")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Project root: {project_root}")
    raise

default_args = {
    'owner': 'financial_analyst',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'financial_news_analysis_pipeline',
    default_args=default_args,
    description='Train sentiment model and analyze financial news titles with LangGraph',
    schedule_interval='@once',
    catchup=False,
    tags=['finance', 'sentiment', 'langgraph']
)

def train_model_task(**context):
    results = train_sentiment_model()
    context['task_instance'].xcom_push(key='model_accuracy', value=results['accuracy'])
    context['task_instance'].xcom_push(key='model_f1', value=results['f1_score'])
    return f"Model trained with accuracy: {results['accuracy']:.4f}, F1-score: {results['f1_score']:.4f}"

def analyze_news_with_langgraph(**context):
    try:
        result = analyze_financial_news(query="finance", hours_back=24)
        
        data_dir = "/opt/airflow/ml/data"
        os.makedirs(data_dir, exist_ok=True)
        
        # Save predictions
        with open(os.path.join(data_dir, "predicted_news.json"), 'w') as f:
            json.dump(result.get("predicted_articles", []), f, indent=2)
        
        # Save full state
        serializable_result = {
            k: v for k, v in result.items()
            if isinstance(v, (str, int, float, bool, list, dict)) or v is None
        }
        with open(os.path.join(data_dir, "workflow_state.json"), 'w') as f:
            json.dump(serializable_result, f, indent=2)
        
        predicted_count = len(result.get("predicted_articles", []))
        workflow_status = result.get("workflow_status", "unknown")
        
        context['task_instance'].xcom_push(key='predicted_articles_count', value=predicted_count)
        context['task_instance'].xcom_push(key='workflow_status', value=workflow_status)
        
        if workflow_status == "failed":
            error = (
                result.get("prediction_error") or
                "Unknown error in LangGraph pipeline"
            )
            raise Exception(f"Workflow failed: {error}")
        
        return f"Successfully analyzed {predicted_count} articles with LangGraph"

    except Exception as e:
        print(f"LangGraph analysis failed: {str(e)}")
        raise

def generate_final_report(**context):
    data_dir = "/opt/airflow/ml/data"
    state_path = os.path.join(data_dir, "workflow_state.json")
    
    if not os.path.exists(state_path):
        raise FileNotFoundError("Workflow state not found. Analysis may have failed.")
    
    with open(state_path, 'r') as f:
        state = json.load(f)
    
    final_report = state.get("final_report", "No report generated")
    report_path = os.path.join(data_dir, "analysis_report.md")
    
    with open(report_path, 'w') as f:
        f.write(final_report)
    
    print("Final report saved successfully")
    print(f"Report preview:\n{final_report[:500]}...")
    return "Final report generated"

# Tasks
train_model = PythonOperator(task_id='train_model', python_callable=train_model_task, dag=dag)
analyze_news = PythonOperator(task_id='analyze_news', python_callable=analyze_news_with_langgraph, dag=dag)
generate_report = PythonOperator(task_id='generate_report', python_callable=generate_final_report, dag=dag)

train_model >> analyze_news >> generate_report